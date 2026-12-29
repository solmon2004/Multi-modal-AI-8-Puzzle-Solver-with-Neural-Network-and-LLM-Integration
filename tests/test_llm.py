"""Tests for Gemini SQLite cache, structured outputs, offline fallback, and tool-calling tutor."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from multimodal_ai_8_puzzle_solver.config import GeminiSettings
from multimodal_ai_8_puzzle_solver.llm import GeminiCache, GeminiClient, PuzzleTutor


def test_sqlite_cache_roundtrip(tmp_path: Path) -> None:
    cache = GeminiCache(tmp_path)
    key = cache.build_key("op", "gemini-3.5-flash-lite", "hello", b"pngbytes")
    assert cache.get(key) is None
    cache.set(key, "op", {"grid": [1, 2, 3, 4, 5, 6, 7, 8, 0]})
    assert cache.get(key) == {"grid": [1, 2, 3, 4, 5, 6, 7, 8, 0]}


def test_offline_tutor_and_explain_fallback(tmp_path: Path) -> None:
    settings = GeminiSettings(api_key="", cache_dir=tmp_path)
    client = GeminiClient(settings)
    assert not client.enabled

    note = client.explain_move(
        board=[1, 2, 3, 4, 5, 6, 7, 0, 8],
        next_board=[1, 2, 3, 4, 5, 6, 7, 8, 0],
        move_dir="L",
        moved_tile=8,
        step_index=1,
        total_steps=1,
        g=1,
        h_before=1,
        h_after=0,
        conflict_before=0,
        conflict_after=0,
    )
    assert note["source"] == "deterministic_fallback"

    tutor = PuzzleTutor(client)
    hint = tutor.chat("Give me a hint", [1, 2, 3, 4, 5, 6, 7, 0, 8])
    assert hint["mode"] == "offline_fallback"
    assert hint["tool_calls"][0]["name"] == "get_hint"

    solv = tutor.chat("Is this solvable?", [1, 2, 3, 4, 5, 6, 8, 7, 0])
    assert "Unsolvable" in solv["reply"]


def test_mocked_vision_verification_and_caching(tmp_path: Path) -> None:
    calls = {"n": 0}

    class _FakeModels:
        def generate_content(self, **_kwargs):
            calls["n"] += 1
            return SimpleNamespace(
                text='{"grid":[1,2,3,4,5,6,7,8,0],"cell_confidence":[0.99,0.99,0.99,0.99,0.99,0.99,0.99,0.99,0.99],"uncertain_cells":[],"is_actually_unsolvable":false,"reasoning":"clear board"}',
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_token_count=140),
            )

    fake_sdk = SimpleNamespace(models=_FakeModels())
    settings = GeminiSettings(api_key="test-key", cache_dir=tmp_path)
    client = GeminiClient(settings, sdk_client=fake_sdk)

    first = client.verify_board_vision(b"fake-png", [2], [{"cell": 2, "pred": 3}])
    second = client.verify_board_vision(b"fake-png", [2], [{"cell": 2, "pred": 3}])
    assert first is not None and second is not None
    assert first["grid"] == [1, 2, 3, 4, 5, 6, 7, 8, 0]
    assert first["cached"] is False
    assert second["cached"] is True
    assert calls["n"] == 1
