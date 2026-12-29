"""Official google-genai SDK wrapper with structured outputs, retries, caching, and offline mode."""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import GeminiSettings
from ..solver import GOAL_STATE, MOVE_NAMES, board_to_str
from .cache import GeminiCache
from .schemas import DirectSolveAttempt, MoveExplanation, VisionBoardVerification


class GeminiClient:
    """Thin hardened adapter around the Google GenAI SDK (`google-genai`)."""

    def __init__(self, settings: GeminiSettings, sdk_client: Any | None = None) -> None:
        self.settings = settings
        self.cache = GeminiCache(settings.cache_dir)
        self._sdk_client = sdk_client
        if self._sdk_client is None and settings.enabled:
            try:
                from google import genai

                self._sdk_client = genai.Client(api_key=settings.api_key)
            except Exception:
                self._sdk_client = None

    @property
    def enabled(self) -> bool:
        return self._sdk_client is not None

    @property
    def sdk_client(self) -> Any:
        return self._sdk_client

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.settings.input_cost_per_1m_usd
            + (output_tokens / 1_000_000.0) * self.settings.output_cost_per_1m_usd
        )

    def _usage_tokens(self, response: Any) -> tuple[int, int, int]:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return 0, 0, 0
        prompt_t = int(getattr(meta, "prompt_token_count", 0) or 0)
        cand_t = int(getattr(meta, "candidates_token_count", 0) or 0)
        total_t = int(getattr(meta, "total_token_count", prompt_t + cand_t) or (prompt_t + cand_t))
        return prompt_t, cand_t, total_t

    def _call_with_retry(self, fn: Any, attempts: int = 3) -> Any:
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(0.8 * (2**attempt))
        raise RuntimeError(f"Gemini request failed after {attempts} attempts: {last_exc}") from last_exc

    def verify_board_vision(
        self,
        warped_board_png: bytes,
        flagged_cells: list[int],
        cnn_top3: list[dict[str, Any]],
        use_cache: bool = True,
    ) -> dict[str, Any] | None:
        """Inspect a rectified 3x3 8-puzzle board image and verify digits 0..8."""
        if not self.enabled:
            return None

        prompt = (
            "You are inspecting a rectified 3x3 8-puzzle board image.\n"
            "First read every cell strictly from the VISUAL pixels in row-major order (indices 0..8, top-left to bottom-right). "
            "Use 0 for the blank/empty tile.\n"
            "A valid 8-puzzle contains each integer 0..8 exactly once. Do NOT invent a digit merely to force "
            "solvability, and do NOT copy an incorrect CNN hint if the visual image shows a different digit.\n"
            "Ensure your `reasoning` string strictly matches the exact digits you output in `grid`.\n"
            f"Cells flagged as uncertain by the local CNN: {flagged_cells}\n"
            f"Local CNN top-3 hints per cell (use only as secondary tie-breaker): {json.dumps(cnn_top3)}\n"
            "Return structured JSON matching the requested schema."
        )
        model = self.settings.vision_model
        cache_key = GeminiCache.build_key("vision_verify", model, prompt, warped_board_png)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True}

        from google.genai import types

        t0 = time.perf_counter()

        sdk = self._sdk_client
        assert sdk is not None

        def _invoke() -> Any:
            return sdk.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=warped_board_png, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VisionBoardVerification,
                    temperature=0.0,
                ),
            )

        try:
            response = self._call_with_retry(_invoke)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            in_t, out_t, total_t = self._usage_tokens(response)
            parsed = VisionBoardVerification.model_validate_json(response.text)
            payload: dict[str, Any] = {
                **parsed.model_dump(),
                "model": model,
                "input_tokens": in_t,
                "output_tokens": out_t,
                "total_tokens": total_t,
                "cost_usd": round(self.estimate_cost_usd(in_t, out_t), 6),
                "latency_ms": round(elapsed_ms, 2),
                "cached": False,
            }
            if use_cache:
                self.cache.set(cache_key, "vision_verify", payload)
            return payload
        except Exception as exc:
            return {
                "grid": None,
                "cell_confidence": [],
                "uncertain_cells": flagged_cells,
                "is_actually_unsolvable": False,
                "reasoning": f"Vision verification unavailable: {exc}",
                "model": model,
                "total_tokens": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cached": False,
            }

    def explain_move(
        self,
        board: list[int],
        next_board: list[int],
        move_dir: str,
        moved_tile: int,
        step_index: int,
        total_steps: int,
        g: int,
        h_before: int,
        h_after: int,
        conflict_before: int,
        conflict_after: int,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Generate a concise explanation strictly grounded in verified A* telemetry."""
        delta_h = h_after - h_before
        delta_c = conflict_after - conflict_before
        fallback = {
            "headline": f"Step {step_index}/{total_steps}: Slide tile {moved_tile} {MOVE_NAMES.get(move_dir, move_dir)}",
            "explanation": (
                f"Sliding tile {moved_tile} {MOVE_NAMES.get(move_dir, move_dir)} changes the "
                f"Manhattan+LinearConflict heuristic from {h_before} to {h_after} ({delta_h:+d}) "
                f"and linear conflicts from {conflict_before} to {conflict_after} ({delta_c:+d}), "
                f"staying on the optimal {total_steps}-move path (g={g}, f={g + h_after})."
            ),
            "strategic_goal": (
                "Resolves a linear conflict"
                if delta_c < 0
                else ("Reduces heuristic distance toward goal" if delta_h < 0 else "Opens space for subsequent optimal slides")
            ),
            "source": "deterministic_fallback",
            "model": None,
            "total_tokens": 0,
        }
        if not self.enabled:
            return fallback

        prompt = (
            "Explain this SINGLE verified optimal 8-puzzle move to a learner in 2-3 crisp sentences. "
            "Do NOT invent alternative moves or change numbers.\n"
            f"Step {step_index} of {total_steps}: Slide tile {moved_tile} {MOVE_NAMES.get(move_dir, move_dir)} ('{move_dir}').\n"
            f"Before board:\n{board_to_str(board)}\n"
            f"After board:\n{board_to_str(next_board)}\n"
            f"Telemetry: g={g}, h_before={h_before}, h_after={h_after} (delta={delta_h:+d}), "
            f"linear_conflicts {conflict_before}->{conflict_after} ({delta_c:+d})."
        )
        model = self.settings.model
        cache_key = GeminiCache.build_key("explain_move", model, prompt)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True}

        from google.genai import types

        sdk = self._sdk_client
        assert sdk is not None
        try:
            response = self._call_with_retry(
                lambda: sdk.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=MoveExplanation,
                        temperature=self.settings.temperature,
                    ),
                )
            )
            _, _, total_t = self._usage_tokens(response)
            parsed = MoveExplanation.model_validate_json(response.text)
            payload = {
                **parsed.model_dump(),
                "source": "gemini",
                "model": model,
                "total_tokens": total_t,
                "cached": False,
            }
            if use_cache:
                self.cache.set(cache_key, "explain_move", payload)
            return payload
        except Exception:
            return fallback

    def solve_direct_llm(
        self,
        board: list[int],
        mode: str = "zero_shot",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Ask Gemini to solve an 8-puzzle directly (strictly for pure-LLM vs. hybrid benchmarking)."""
        if not self.enabled:
            return {"moves": [], "reasoning": "Gemini API key not configured", "total_tokens": 0, "latency_ms": 0.0, "enabled": False}

        cot_note = (
            "Think step by step internally about placing tiles 1,2,3 then 4,5,6 then 7,8,0, "
            "and ensure every move is strictly adjacent to 0."
            if mode == "cot"
            else "Respond concisely with the move sequence."
        )
        prompt = (
            "Solve this 3x3 8-puzzle to reach goal state (1 2 3 / 4 5 6 / 7 8 _).\n"
            "Move notation refers to the direction the NUMBERED TILE slides into the blank (_): "
            "'U' (tile below blank slides up), 'D' (tile above slides down), "
            "'L' (tile right slides left), 'R' (tile left slides right).\n"
            f"Start state:\n{board_to_str(board)}\n"
            f"Goal state:\n{board_to_str(GOAL_STATE)}\n"
            f"{cot_note}"
        )
        model = self.settings.model
        cache_key = GeminiCache.build_key(f"direct_solve_{mode}", model, prompt)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True, "enabled": True}

        from google.genai import types

        sdk = self._sdk_client
        assert sdk is not None
        t0 = time.perf_counter()
        try:
            response = self._call_with_retry(
                lambda: sdk.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DirectSolveAttempt,
                        temperature=0.0,
                    ),
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            in_t, out_t, total_t = self._usage_tokens(response)
            parsed = DirectSolveAttempt.model_validate_json(response.text)
            payload = {
                "moves": [m.strip().upper() for m in parsed.moves if m.strip()],
                "reasoning": parsed.reasoning,
                "model": model,
                "input_tokens": in_t,
                "output_tokens": out_t,
                "total_tokens": total_t,
                "cost_usd": round(self.estimate_cost_usd(in_t, out_t), 6),
                "latency_ms": round(elapsed_ms, 2),
                "cached": False,
                "enabled": True,
            }
            if use_cache:
                self.cache.set(cache_key, f"direct_solve_{mode}", payload)
            return payload
        except Exception as exc:
            return {
                "moves": [],
                "reasoning": f"error: {exc}",
                "model": model,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cached": False,
                "enabled": True,
            }

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model": self.settings.model,
            "vision_model": self.settings.vision_model,
            "mode": "live" if self.enabled else "offline_fallback",
        }
