"""Generate reproducible benchmark tables, charts, and BENCHMARKS.md report."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from multimodal_ai_8_puzzle_solver.config import find_project_root, load_settings
from multimodal_ai_8_puzzle_solver.data import load_real_eval_manifest
from multimodal_ai_8_puzzle_solver.llm import GeminiClient
from multimodal_ai_8_puzzle_solver.models import TileClassifier
from multimodal_ai_8_puzzle_solver.solver import (
    apply_move,
    generate_puzzle_suite,
    is_solvable,
    solve_astar,
    solve_bfs,
    solve_idastar,
)
from multimodal_ai_8_puzzle_solver.solver.state import GOAL_STATE, parse_board
from multimodal_ai_8_puzzle_solver.vision import extract_and_decode_board


def _benchmark_models(models_dir: Path, docs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_file in sorted(models_dir.glob("*_metrics.json")):
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "run": metrics_file.stem.replace("_metrics", ""),
                "model": data["model_name"],
                "dataset": data["dataset_name"],
                "params": data["num_params"],
                "val_macro_f1": round(float(data["best_val_macro_f1"]), 4),
                "test_accuracy": data["test_metrics"]["accuracy"],
                "test_macro_f1": data["test_metrics"]["macro_f1"],
                "per_domain_accuracy": data["test_metrics"].get("per_domain_accuracy", {}),
                "train_time_s": data["train_time_s"],
            }
        )

    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [r["run"] for r in rows]
        accs = [r["test_accuracy"] * 100 for r in rows]
        f1s = [r["test_macro_f1"] * 100 for r in rows]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")
        ax.bar(x - 0.18, accs, width=0.35, label="Test Accuracy (%)", color="#38bdf8")
        ax.bar(x + 0.18, f1s, width=0.35, label="Macro F1 (%)", color="#10b981")
        ax.set_xticks(x, names, rotation=18, ha="right", color="#e2e8f0", fontsize=8)
        ax.set_ylim(max(0, min(accs + f1s) - 10), 101)
        ax.set_ylabel("Score (%)", color="#cbd5e1")
        ax.set_title("Model & Dataset Ablation Comparison", color="#f8fafc")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(axis="y", color="#334155", alpha=0.5)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
        plt.tight_layout()
        fig.savefig(docs_dir / "model_comparison.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
    return rows


def _benchmark_solvers(docs_dir: Path, per_depth: int = 5) -> list[dict[str, Any]]:
    depths = (4, 8, 12, 16, 20)
    suite = generate_puzzle_suite(depths=depths, per_depth=per_depth, seed=42)
    configs = [
        ("BFS", lambda b: solve_bfs(b, max_nodes=80_000)),
        ("A* (Misplaced)", lambda b: solve_astar(b, heuristic="misplaced", max_nodes=120_000)),
        ("A* (Manhattan)", lambda b: solve_astar(b, heuristic="manhattan", max_nodes=120_000)),
        ("A* (Manhattan+LC)", lambda b: solve_astar(b, heuristic="manhattan_linear", max_nodes=120_000)),
        ("IDA* (Manhattan+LC)", lambda b: solve_idastar(b, heuristic="manhattan_linear", max_nodes=600_000)),
    ]

    rows: list[dict[str, Any]] = []
    for depth in depths:
        boards = [item["board"] for item in suite if item["target_depth"] == depth]
        for label, fn in configs:
            solved_n = 0
            nodes: list[int] = []
            times: list[float] = []
            for b in boards:
                res = fn(b)
                if res.solved:
                    solved_n += 1
                    nodes.append(res.nodes_expanded)
                    times.append(res.runtime_ms)
            rows.append(
                {
                    "depth": depth,
                    "algorithm": label,
                    "solve_rate": round(solved_n / max(1, len(boards)), 3),
                    "avg_nodes_expanded": round(float(np.mean(nodes)), 1) if nodes else None,
                    "avg_runtime_ms": round(float(np.mean(times)), 3) if times else None,
                }
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    colors = ["#f43f5e", "#f59e0b", "#38bdf8", "#10b981", "#a78bfa"]
    for (label, _), col in zip(configs, colors, strict=True):
        pts = [(r["depth"], r["avg_nodes_expanded"]) for r in rows if r["algorithm"] == label and r["avg_nodes_expanded"] is not None]
        if pts:
            ax.plot([p[0] for p in pts], [max(1.0, p[1]) for p in pts], marker="o", label=label, color=col, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Optimal Solution Depth (moves)", color="#cbd5e1")
    ax.set_ylabel("Avg Nodes Expanded (log scale)", color="#cbd5e1")
    ax.set_title("Search Efficiency: Uninformed vs. Admissible Heuristics", color="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(color="#334155", alpha=0.55)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(docs_dir / "solver_efficiency.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return rows


def _benchmark_board_decoders(
    eval_dir: Path,
    real_eval_dir: Path,
    classifier: TileClassifier,
    gemini: GeminiClient | None,
    use_gemini: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {"synthetic_ood": [], "real_photo_ood": []}
    if not classifier.is_ready:
        return results

    def _eval_set(items: list[dict[str, Any]], base_dir: Path | None) -> list[dict[str, Any]]:
        modes = ["naive", "hungarian"] + (["hybrid"] if use_gemini and gemini and gemini.enabled else [])
        out: list[dict[str, Any]] = []
        for mode in modes:
            exact = 0
            tile_ok = 0
            tile_tot = 0
            escalated = 0
            tokens = 0
            latencies: list[float] = []
            for item in items:
                img_path = Path(item["path"]) if base_dir is None else (base_dir / str(item["path"]))
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                res = extract_and_decode_board(
                    img,
                    classifier=classifier,
                    gemini_client=gemini,
                    decoder_mode=mode,
                    use_gemini=(mode == "hybrid"),
                    include_gradcam=False,
                )
                gt = item["board"]
                latencies.append(res.latency_ms)
                if res.final_board == gt:
                    exact += 1
                tile_ok += sum(1 for a, b in zip(res.final_board, gt, strict=True) if a == b)
                tile_tot += 9
                if res.escalated_to_gemini:
                    escalated += 1
                tokens += res.gemini_tokens
            n = max(1, len(latencies))
            out.append(
                {
                    "decoder": mode,
                    "boards": len(latencies),
                    "tile_accuracy": round(tile_ok / max(1, tile_tot), 4),
                    "full_board_exact_match": round(exact / n, 4),
                    "escalation_rate": round(escalated / n, 4),
                    "avg_tokens": round(tokens / n, 1),
                    "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
                }
            )
        return out

    manifest_path = eval_dir / "manifest.json"
    if manifest_path.is_file():
        synth_items = json.loads(manifest_path.read_text(encoding="utf-8")).get("boards", [])
        results["synthetic_ood"] = _eval_set(synth_items, eval_dir)

    real_items = load_real_eval_manifest(real_eval_dir)
    if real_items:
        results["real_photo_ood"] = _eval_set(real_items, None)
    return results


def _benchmark_pure_llm_vs_hybrid(gemini: GeminiClient, per_depth: int = 3) -> list[dict[str, Any]]:
    if not gemini.enabled:
        return []
    depths = (4, 8, 12, 16)
    suite = generate_puzzle_suite(depths=depths, per_depth=per_depth, seed=99)
    rows: list[dict[str, Any]] = []

    for depth in depths:
        boards = [item["board"] for item in suite if item["target_depth"] == depth]
        for mode in ("zero_shot", "cot", "hybrid_astar"):
            valid_n = 0
            solved_n = 0
            optimal_n = 0
            latencies: list[float] = []
            tokens = 0
            for b in boards:
                opt = solve_astar(b, heuristic="manhattan_linear")
                if mode == "hybrid_astar":
                    valid_n += 1
                    solved_n += 1 if opt.solved else 0
                    optimal_n += 1 if opt.solved else 0
                    latencies.append(opt.runtime_ms)
                    continue

                attempt = gemini.solve_direct_llm(b, mode=mode)
                latencies.append(float(attempt.get("latency_ms", 0.0)))
                tokens += int(attempt.get("total_tokens", 0))
                cur = parse_board(b)
                all_legal = True
                for mv in attempt.get("moves", []):
                    try:
                        cur = apply_move(cur, mv)
                    except Exception:
                        all_legal = False
                        break
                if all_legal:
                    valid_n += 1
                    if cur == GOAL_STATE:
                        solved_n += 1
                        if len(attempt.get("moves", [])) == opt.solution_length:
                            optimal_n += 1
            n = max(1, len(boards))
            rows.append(
                {
                    "depth": depth,
                    "method": mode,
                    "legal_rate": round(valid_n / n, 3),
                    "solve_rate": round(solved_n / n, 3),
                    "optimal_rate": round(optimal_n / n, 3),
                    "avg_latency_ms": round(float(np.mean(latencies)), 2),
                    "avg_tokens": round(tokens / n, 1),
                }
            )
    return rows


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = [
        "# Benchmark & Ablation Report",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "## 1. Classifier & Dataset Ablation",
        "",
    ]
    if summary["models"]:
        lines += [
            "| Run | Model | Dataset | Params | Val Macro-F1 | Test Acc | Test Macro-F1 | Train Time (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in summary["models"]:
            lines.append(
                f"| `{r['run']}` | {r['model']} | {r['dataset']} | {r['params']:,} | "
                f"{r['val_macro_f1']:.4f} | {r['test_accuracy']:.4f} | {r['test_macro_f1']:.4f} | {r['train_time_s']} |"
            )
    else:
        lines.append("_No model metrics found yet. Run training in Colab or `scripts/train.py`._")

    lines += ["", "## 2. End-to-End Board Reconstruction", ""]
    synth = summary["decoders"].get("synthetic_ood", [])
    if synth:
        lines += [
            "### Synthetic OOD Boards (unseen font families & MNIST test split)",
            "",
            "| Decoder | Boards | Tile Acc | Full-Board Exact Match | Gemini Escalation Rate | Avg Tokens | Avg Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in synth:
            lines.append(
                f"| `{r['decoder']}` | {r['boards']} | {r['tile_accuracy']:.4f} | "
                f"{r['full_board_exact_match']:.4f} | {r['escalation_rate']:.4f} | {r['avg_tokens']} | {r['avg_latency_ms']} |"
            )
    else:
        lines.append("_Skipped (no trained weights loaded)._")

    real = summary["decoders"].get("real_photo_ood", [])
    if real:
        lines += [
            "",
            "### Real Photograph OOD Boards (`data/real_eval/`)",
            "",
            "| Decoder | Boards | Tile Acc | Full-Board Exact Match | Gemini Escalation Rate | Avg Tokens | Avg Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in real:
            lines.append(
                f"| `{r['decoder']}` | {r['boards']} | {r['tile_accuracy']:.4f} | "
                f"{r['full_board_exact_match']:.4f} | {r['escalation_rate']:.4f} | {r['avg_tokens']} | {r['avg_latency_ms']} |"
            )

    lines += [
        "",
        "## 3. Search Engine Efficiency",
        "",
        "| Depth | Algorithm | Solve Rate | Avg Nodes Expanded | Avg Runtime (ms) |",
        "|---:|---|---:|---:|---:|",
    ]
    for r in summary["solvers"]:
        nodes = "limit" if r["avg_nodes_expanded"] is None else f"{r['avg_nodes_expanded']:,.1f}"
        ms = "limit" if r["avg_runtime_ms"] is None else f"{r['avg_runtime_ms']:.3f}"
        lines.append(f"| {r['depth']} | {r['algorithm']} | {r['solve_rate']:.2f} | {nodes} | {ms} |")

    if summary["pure_llm_vs_hybrid"]:
        lines += [
            "",
            "## 4. Pure Gemini vs. Neuro-Symbolic Hybrid",
            "",
            "| Depth | Method | Legal Rate | Solve Rate | Optimal Rate | Avg Latency (ms) | Avg Tokens |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for r in summary["pure_llm_vs_hybrid"]:
            lines.append(
                f"| {r['depth']} | `{r['method']}` | {r['legal_rate']:.2f} | {r['solve_rate']:.2f} | "
                f"{r['optimal_rate']:.2f} | {r['avg_latency_ms']} | {r['avg_tokens']} |"
            )

    # Sanity note for solvability
    if not is_solvable((1, 2, 3, 4, 5, 6, 8, 7, 0)):
        lines += ["", "_Parity validator self-check passed during report generation._"]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 8-puzzle AI benchmark suite.")
    parser.add_argument("--include-gemini-eval", action="store_true", help="Include live Gemini vision escalation and pure-LLM baselines.")
    parser.add_argument("--per-depth", type=int, default=5)
    args = parser.parse_args()

    root = find_project_root()
    cfg = load_settings(root)
    docs_dir = root / "docs" / "benchmarks"
    docs_dir.mkdir(parents=True, exist_ok=True)

    classifier = TileClassifier(
        model_path=cfg.resolve(cfg.model_path),
        onnx_path=cfg.resolve(cfg.onnx_path),
        temperature_path=cfg.resolve(cfg.temperature_path),
        prefer_onnx=cfg.use_onnx,
    )
    gemini = GeminiClient(cfg.gemini) if args.include_gemini_eval else None

    cal_file = docs_dir / "calibration_and_export.json"
    cal_data = json.loads(cal_file.read_text(encoding="utf-8")) if cal_file.is_file() else None

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classifier_status": classifier.status_dict(),
        "calibration": cal_data,
        "models": _benchmark_models(root / "models", docs_dir),
        "decoders": _benchmark_board_decoders(
            root / "data" / "synthetic_eval",
            root / "data" / "real_eval",
            classifier,
            gemini,
            use_gemini=args.include_gemini_eval,
        ),
        "solvers": _benchmark_solvers(docs_dir, per_depth=args.per_depth),
        "pure_llm_vs_hybrid": _benchmark_pure_llm_vs_hybrid(gemini, per_depth=3) if gemini else [],
    }

    (docs_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, docs_dir / "BENCHMARKS.md")
    print(f"Benchmark report saved to {docs_dir / 'BENCHMARKS.md'}")


if __name__ == "__main__":
    main()
