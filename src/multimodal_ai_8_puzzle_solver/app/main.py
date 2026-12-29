"""FastAPI service exposing vision extraction, optimal search, Gemini tutoring, and benchmarks."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import AppSettings, load_settings
from ..llm import GeminiClient, PuzzleTutor
from ..models import TileClassifier
from ..solver import (
    GOAL_STATE,
    HARDEST_31_MOVES,
    SPIRAL_GOAL_STATE,
    blank_row_from_bottom,
    compare_algorithms,
    count_inversions,
    count_inversions_15,
    generate_puzzle,
    generate_puzzle_15,
    generate_unsolvable_puzzle,
    is_solvable,
    is_solvable_15,
    is_valid_permutation,
    parse_board,
    solve_astar,
    solve_bfs,
    solve_idastar,
    solve_puzzle_15,
)
from ..vision import extract_and_decode_board
from .gif_export import render_solution_gif


class SolveRequest(BaseModel):
    board: list[int] = Field(min_length=9, max_length=9)
    goal: list[int] | None = Field(default=None, min_length=9, max_length=9)
    algorithm: str = Field(default="astar", pattern="^(bfs|astar|idastar)$")
    heuristic: str = Field(default="manhattan_linear", pattern="^(misplaced|manhattan|manhattan_linear)$")
    compare_all: bool = True


class GenerateRequest(BaseModel):
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard|worst31|unsolvable)$")
    seed: int | None = None


class ExplainRequest(BaseModel):
    board: list[int] = Field(min_length=9, max_length=9)
    next_board: list[int] = Field(min_length=9, max_length=9)
    move_dir: str
    moved_tile: int
    step_index: int
    total_steps: int
    g: int
    h_before: int
    h_after: int
    conflict_before: int = 0
    conflict_after: int = 0


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    board: list[int] = Field(min_length=9, max_length=9)
    goal: list[int] | None = Field(default=None, min_length=9, max_length=9)
    history: list[ChatTurn] = Field(default_factory=list)


class GifExportRequest(BaseModel):
    board: list[int] | None = None
    goal: list[int] | None = None
    algorithm: str = "astar"
    heuristic: str = "manhattan_linear"
    steps: list[dict[str, Any]] | None = None


class Solve15Request(BaseModel):
    board: list[int] = Field(min_length=16, max_length=16)


class Generate15Request(BaseModel):
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    seed: int | None = None


class AppState:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.classifier = TileClassifier(
            model_path=settings.resolve(settings.model_path),
            onnx_path=settings.resolve(settings.onnx_path),
            temperature_path=settings.resolve(settings.temperature_path),
            prefer_onnx=settings.use_onnx,
        )
        self.gemini = GeminiClient(settings.gemini)
        self.tutor = PuzzleTutor(self.gemini, max_tool_rounds=settings.gemini.max_tool_rounds)

    def reload_models(self) -> None:
        self.classifier = TileClassifier(
            model_path=self.settings.resolve(self.settings.model_path),
            onnx_path=self.settings.resolve(self.settings.onnx_path),
            temperature_path=self.settings.resolve(self.settings.temperature_path),
            prefer_onnx=self.settings.use_onnx,
        )


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(
        title="Multi-modal AI 8-Puzzle Solver with Neural Network and LLM Integration",
        version="0.1.0",
        description="Neuro-symbolic 8-Puzzle API combining PyTorch/ONNX digit classification, OpenCV board extraction, optimal search, and Gemini multimodal orchestration.",
        lifespan=lifespan,
    )
    app.state.core = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    samples_dir = cfg.project_root / "data" / "samples"
    benchmarks_dir = cfg.project_root / "docs" / "benchmarks"

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        sample_manifest = samples_dir / "manifest.json"
        sample_count = 0
        if sample_manifest.is_file():
            try:
                sample_count = len(json.loads(sample_manifest.read_text(encoding="utf-8")))
            except Exception:
                sample_count = 0
        return {
            "status": "ok",
            "classifier": state.classifier.status_dict(),
            "gemini": state.gemini.status_dict(),
            "confidence_threshold": cfg.confidence_threshold,
            "sample_count": sample_count,
            "benchmarks_available": (benchmarks_dir / "summary.json").is_file(),
        }

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        manifest_path = samples_dir / "manifest.json"
        if not manifest_path.is_file():
            return {"samples": []}
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in items:
            item["url"] = f"/api/samples/{item['id']}/image"
        return {"samples": items}

    @app.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str) -> FileResponse:
        manifest_path = samples_dir / "manifest.json"
        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="Sample gallery not generated yet.")
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        match = next((x for x in items if x.get("id") == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample id: {sample_id}")
        img_path = samples_dir / str(match["filename"])
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Sample image missing on disk.")
        return FileResponse(img_path, media_type="image/png")

    @app.post("/api/extract")
    async def extract_board(
        file: UploadFile = File(...),  # noqa: B008
        decoder_mode: str = Form("hybrid"),
        use_gemini: bool = Form(True),
        include_gradcam: bool = Form(True),
        confidence_threshold: float | None = Form(None),
        corners_json: str | None = Form(None),
        goal_json: str | None = Form(None),
        auto_orient: bool = Form(True),
    ) -> dict[str, Any]:
        if not state.classifier.is_ready:
            raise HTTPException(
                status_code=503,
                detail="Trained classifier weights not found under models/. Run Colab notebook or scripts/train.py first.",
            )
        max_upload_bytes = 15 * 1024 * 1024
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        if len(raw) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds the 15 MB limit.")
        arr = np.frombuffer(raw, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode image file.")

        manual_corners: list[list[float]] | None = None
        if corners_json:
            try:
                parsed = json.loads(corners_json)
                if isinstance(parsed, list) and len(parsed) == 4:
                    manual_corners = [[float(p[0]), float(p[1])] for p in parsed]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid corners_json: {exc}") from exc

        mode = decoder_mode.lower()
        if mode not in {"naive", "hungarian", "hybrid"}:
            raise HTTPException(status_code=400, detail="decoder_mode must be 'naive', 'hungarian', or 'hybrid'.")

        target_goal: list[int] = list(GOAL_STATE)
        if goal_json:
            try:
                parsed_g = json.loads(goal_json)
                if isinstance(parsed_g, list) and len(parsed_g) == 9 and is_valid_permutation(parsed_g):
                    target_goal = [int(x) for x in parsed_g]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid goal_json: {exc}") from exc

        thresh = confidence_threshold if confidence_threshold is not None else cfg.confidence_threshold
        result = extract_and_decode_board(
            image_bgr=image_bgr,
            classifier=state.classifier,
            gemini_client=state.gemini,
            decoder_mode=mode,
            confidence_threshold=float(max(0.1, min(0.999, thresh))),
            warped_size=cfg.warped_board_size,
            margin_ratio=cfg.tile_margin_ratio,
            blank_ink_ratio_threshold=cfg.blank_ink_ratio_threshold,
            blank_std_threshold=cfg.blank_std_threshold,
            manual_corners=manual_corners,
            use_gemini=use_gemini,
            include_gradcam=include_gradcam,
            goal=target_goal,
            auto_orient=auto_orient,
        )
        return result.to_dict()

    @app.post("/api/solve")
    def solve_endpoint(req: SolveRequest) -> dict[str, Any]:
        target_goal = tuple(req.goal) if req.goal is not None else GOAL_STATE
        if req.algorithm == "bfs":
            result = solve_bfs(req.board, max_nodes=cfg.max_bfs_nodes, goal=target_goal)
        elif req.algorithm == "idastar":
            result = solve_idastar(req.board, heuristic=req.heuristic, max_nodes=cfg.max_idastar_nodes, goal=target_goal)
        else:
            result = solve_astar(req.board, heuristic=req.heuristic, max_nodes=cfg.max_astar_nodes, goal=target_goal)

        payload = result.to_dict()
        if req.compare_all and result.solvable:
            payload["comparison"] = compare_algorithms(
                req.board,
                max_bfs_nodes=min(cfg.max_bfs_nodes, 120_000),
                max_astar_nodes=min(cfg.max_astar_nodes, 300_000),
                max_idastar_nodes=min(cfg.max_idastar_nodes, 1_500_000),
                goal=target_goal,
            )
        else:
            payload["comparison"] = []
        payload["alt_goal_solvable"] = {
            "standard": is_solvable(req.board, GOAL_STATE),
            "spiral": is_solvable(req.board, SPIRAL_GOAL_STATE),
        }
        return payload

    @app.post("/api/generate")
    def generate_endpoint(req: GenerateRequest) -> dict[str, Any]:
        diff = req.difficulty
        if diff == "easy":
            board = generate_puzzle(7, seed=req.seed, exact=True)
        elif diff == "medium":
            board = generate_puzzle(14, seed=req.seed, exact=True)
        elif diff == "hard":
            board = generate_puzzle(22, seed=req.seed, exact=True)
        elif diff == "worst31":
            board = HARDEST_31_MOVES
        else:
            board = generate_unsolvable_puzzle(seed=req.seed)

        parsed = parse_board(board)
        valid = is_valid_permutation(parsed)
        inv = count_inversions(parsed) if valid else -1
        return {
            "difficulty": diff,
            "board": list(parsed),
            "solvable": is_solvable(parsed),
            "inversions": inv,
        }

    @app.post("/api/explain")
    def explain_endpoint(req: ExplainRequest) -> dict[str, Any]:
        return state.gemini.explain_move(
            board=req.board,
            next_board=req.next_board,
            move_dir=req.move_dir,
            moved_tile=req.moved_tile,
            step_index=req.step_index,
            total_steps=req.total_steps,
            g=req.g,
            h_before=req.h_before,
            h_after=req.h_after,
            conflict_before=req.conflict_before,
            conflict_after=req.conflict_after,
        )

    @app.post("/api/chat")
    def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
        hist = [{"role": t.role, "content": t.content} for t in req.history]
        return state.tutor.chat(message=req.message, board=req.board, history=hist, goal=req.goal)

    @app.post("/api/export/gif")
    def export_gif(req: GifExportRequest) -> Response:
        target_goal = tuple(req.goal) if req.goal is not None else GOAL_STATE
        steps = req.steps
        if not steps:
            if not req.board:
                raise HTTPException(status_code=400, detail="Provide either 'steps' or 'board'.")
            res = (
                solve_idastar(req.board, heuristic=req.heuristic, goal=target_goal)
                if req.algorithm == "idastar"
                else solve_astar(req.board, heuristic=req.heuristic, goal=target_goal)
            )
            if not res.solved:
                raise HTTPException(status_code=400, detail=res.error or "Board could not be solved.")
            steps = res.to_dict()["steps"]
        gif_bytes = render_solution_gif(steps, goal=target_goal)
        return Response(
            content=gif_bytes,
            media_type="image/gif",
            headers={"Content-Disposition": 'attachment; filename="multimodal-ai-8-puzzle-solution.gif"'},
        )

    @app.post("/api/puzzle15/generate")
    def generate_15_endpoint(req: Generate15Request) -> dict[str, Any]:
        steps_map = {"easy": 10, "medium": 16, "hard": 24}
        board = generate_puzzle_15(scramble_steps=steps_map[req.difficulty], seed=req.seed)
        return {
            "difficulty": req.difficulty,
            "board": board,
            "solvable": is_solvable_15(board),
            "inversions": count_inversions_15(board),
            "blank_row_from_bottom": blank_row_from_bottom(board),
        }

    @app.post("/api/puzzle15/solve")
    def solve_15_endpoint(req: Solve15Request) -> dict[str, Any]:
        return solve_puzzle_15(req.board).to_dict()

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        summary_file = benchmarks_dir / "summary.json"
        artifacts: list[dict[str, str]] = []
        if benchmarks_dir.is_dir():
            for png in sorted(benchmarks_dir.glob("*.png")):
                artifacts.append({"name": png.stem.replace("_", " ").title(), "filename": png.name, "url": f"/api/benchmarks/image/{png.name}"})
        if not summary_file.is_file():
            return {"available": False, "summary": None, "artifacts": artifacts}
        return {
            "available": True,
            "summary": json.loads(summary_file.read_text(encoding="utf-8")),
            "artifacts": artifacts,
        }

    @app.get("/api/benchmarks/image/{filename}")
    def get_benchmark_image(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = benchmarks_dir / safe_name
        if not target.is_file() or target.suffix.lower() != ".png":
            raise HTTPException(status_code=404, detail="Benchmark figure not found.")
        return FileResponse(target, media_type="image/png")

    @app.post("/api/models/reload")
    def reload_models() -> dict[str, Any]:
        state.reload_models()
        return state.classifier.status_dict()

    # Serve compiled React SPA in Docker / production builds.
    frontend_dist = cfg.project_root / "frontend" / "dist"
    if frontend_dist.is_dir():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = frontend_dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(frontend_dist / "index.html")

    return app


app = create_app()
