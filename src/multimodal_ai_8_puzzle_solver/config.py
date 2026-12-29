"""Centralized configuration loading from YAML files and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def find_project_root() -> Path:
    """Locate the repository root containing pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class GeminiSettings:
    api_key: str = ""
    model: str = "gemini-3.5-flash-lite"
    vision_model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.2
    max_tool_rounds: int = 5
    timeout_s: float = 30.0
    cache_dir: Path = Path(".cache/gemini")
    input_cost_per_1m_usd: float = 0.15
    output_cost_per_1m_usd: float = 0.60

    @property
    def enabled(self) -> bool:
        return bool(self.api_key.strip())


@dataclass(frozen=True)
class AppSettings:
    project_root: Path = field(default_factory=find_project_root)
    model_path: Path = Path("models/best_model.pt")
    onnx_path: Path = Path("models/best_model.onnx")
    temperature_path: Path = Path("models/temperature.json")
    use_onnx: bool = True
    confidence_threshold: float = 0.85
    warped_board_size: int = 288
    tile_margin_ratio: float = 0.10
    blank_ink_ratio_threshold: float = 0.015
    blank_std_threshold: float = 10.0
    max_bfs_nodes: int = 200_000
    max_astar_nodes: int = 400_000
    max_idastar_nodes: int = 2_000_000
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    gemini: GeminiSettings = field(default_factory=GeminiSettings)

    def resolve(self, rel_or_abs: Path) -> Path:
        return rel_or_abs if rel_or_abs.is_absolute() else self.project_root / rel_or_abs


def load_settings(root: Path | None = None) -> AppSettings:
    """Load merged application settings from .env, configs/app.yaml, and env vars."""
    project_root = root or find_project_root()
    env_file = project_root / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)

    raw = _load_yaml(project_root / "configs" / "app.yaml")
    g_raw = raw.get("gemini", {}) if isinstance(raw.get("gemini"), dict) else {}

    cors_env = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    cors_origins = tuple(item.strip() for item in cors_env.split(",") if item.strip())

    gemini = GeminiSettings(
        api_key=os.getenv("GEMINI_API_KEY", ""),
        model=os.getenv("GEMINI_MODEL", str(g_raw.get("model", "gemini-3.5-flash-lite"))),
        vision_model=os.getenv(
            "GEMINI_VISION_MODEL", str(g_raw.get("vision_model", "gemini-3.5-flash-lite"))
        ),
        temperature=float(g_raw.get("temperature", 0.2)),
        max_tool_rounds=int(g_raw.get("max_tool_rounds", 5)),
        timeout_s=float(os.getenv("GEMINI_TIMEOUT_S", "30")),
        cache_dir=Path(os.getenv("GEMINI_CACHE_DIR", ".cache/gemini")),
        input_cost_per_1m_usd=float(g_raw.get("input_cost_per_1m_usd", 0.15)),
        output_cost_per_1m_usd=float(g_raw.get("output_cost_per_1m_usd", 0.60)),
    )

    return AppSettings(
        project_root=project_root,
        model_path=Path(os.getenv("MULTIMODAL_8PUZZLE_MODEL_PATH", "models/best_model.pt")),
        onnx_path=Path(os.getenv("MULTIMODAL_8PUZZLE_ONNX_PATH", "models/best_model.onnx")),
        temperature_path=Path(os.getenv("MULTIMODAL_8PUZZLE_TEMP_PATH", "models/temperature.json")),
        use_onnx=_parse_bool(os.getenv("USE_ONNX"), True),
        confidence_threshold=float(
            os.getenv("CONFIDENCE_THRESHOLD", str(raw.get("confidence_threshold", 0.85)))
        ),
        warped_board_size=int(raw.get("warped_board_size", 288)),
        tile_margin_ratio=float(raw.get("tile_margin_ratio", 0.10)),
        blank_ink_ratio_threshold=float(raw.get("blank_ink_ratio_threshold", 0.015)),
        blank_std_threshold=float(raw.get("blank_std_threshold", 10.0)),
        max_bfs_nodes=int(raw.get("max_bfs_nodes", 200_000)),
        max_astar_nodes=int(raw.get("max_astar_nodes", 400_000)),
        max_idastar_nodes=int(raw.get("max_idastar_nodes", 2_000_000)),
        cors_origins=cors_origins,
        gemini=gemini,
    )
