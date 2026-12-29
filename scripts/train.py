"""Train MLP, PuzzleCNN, or CompactResNet classifiers with full experiment logging."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from multimodal_ai_8_puzzle_solver.config import find_project_root
from multimodal_ai_8_puzzle_solver.data import NPZTileDataset
from multimodal_ai_8_puzzle_solver.data.dataset import DOMAIN_NAMES
from multimodal_ai_8_puzzle_solver.models import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds: np.ndarray, labels: np.ndarray, domains: np.ndarray | None = None) -> dict[str, Any]:
    acc = float(np.mean(preds == labels))
    f1s: list[float] = []
    for c in range(9):
        tp = float(np.sum((preds == c) & (labels == c)))
        fp = float(np.sum((preds == c) & (labels != c)))
        fn = float(np.sum((preds != c) & (labels == c)))
        denom = (2.0 * tp + fp + fn)
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    by_domain: dict[str, float] = {}
    if domains is not None:
        for d_id, d_name in DOMAIN_NAMES.items():
            mask = domains == d_id
            if np.any(mask):
                by_domain[d_name] = round(float(np.mean(preds[mask] == labels[mask])), 5)

    return {
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "per_domain_accuracy": by_domain,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader[Any], device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_domains: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0

    for x, y, dom in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_domains.append(dom.numpy())

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_domains, axis=0),
        total_loss / max(1, total_n),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 8-puzzle digit classifier.")
    parser.add_argument("--model", choices=["mlp", "cnn", "resnet"], default="cnn")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--dataset-name", default="multidomain")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-as-best", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    root = find_project_root()
    dataset_path = args.dataset or (root / "data" / "processed" / f"{args.dataset_name}_dataset.npz")
    output_dir = args.output_dir or (root / "models")
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = min(args.epochs, 4) if args.quick else args.epochs

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_ds = NPZTileDataset(dataset_path, split="train")
    val_ds = NPZTileDataset(dataset_path, split="val")
    test_ds = NPZTileDataset(dataset_path, split="test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    model = build_model(args.model, num_classes=9, dropout=args.dropout).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0
    t_start = time.perf_counter()

    print(f"Training {args.model} ({params:,} params) on {args.dataset_name} using {device} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
        scheduler.step()

        val_logits, val_labels, val_doms, val_loss = evaluate(model, val_loader, device)
        val_preds = np.argmax(val_logits, axis=1)
        val_metrics = compute_metrics(val_preds, val_labels, val_doms)
        train_loss = running_loss / max(1, seen)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch} (patience={args.patience}).")
                break

    train_time_s = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    test_logits, test_labels, test_doms, test_loss = evaluate(model, test_loader, device)
    test_preds = np.argmax(test_logits, axis=1)
    test_metrics = compute_metrics(test_preds, test_labels, test_doms)

    run_name = f"{args.model}_{args.dataset_name}"
    ckpt_path = output_dir / f"{run_name}.pt"
    ckpt = {
        "model_name": args.model,
        "dataset_name": args.dataset_name,
        "dropout": args.dropout,
        "num_params": params,
        "seed": args.seed,
        "state_dict": best_state,
        "best_val_macro_f1": best_f1,
        "test_metrics": test_metrics,
        "test_loss": round(test_loss, 5),
        "train_time_s": train_time_s,
        "history": history,
    }
    torch.save(ckpt, ckpt_path)
    if args.save_as_best:
        torch.save(ckpt, output_dir / "best_model.pt")

    metrics_path = output_dir / f"{run_name}_metrics.json"
    metrics_payload = {k: v for k, v in ckpt.items() if k != "state_dict"}
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(
        f"Saved {ckpt_path} | test_acc={test_metrics['accuracy']:.4f} "
        f"| test_f1={test_metrics['macro_f1']:.4f} | time={train_time_s}s"
    )


if __name__ == "__main__":
    main()
