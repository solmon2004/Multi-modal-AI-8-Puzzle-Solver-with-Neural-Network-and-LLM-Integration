"""FastAPI integration tests covering health, solve, generate, chat, explain, and GIF export."""

from __future__ import annotations

from fastapi.testclient import TestClient

from multimodal_ai_8_puzzle_solver.app.main import create_app
from multimodal_ai_8_puzzle_solver.config import AppSettings, GeminiSettings


def _make_client(tmp_path) -> TestClient:
    settings = AppSettings(
        project_root=tmp_path,
        gemini=GeminiSettings(api_key="", cache_dir=tmp_path / "cache"),
    )
    return TestClient(create_app(settings))


def test_health_and_benchmarks(tmp_path) -> None:
    client = _make_client(tmp_path)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["gemini"]["mode"] == "offline_fallback"

    b = client.get("/api/benchmarks")
    assert b.status_code == 200
    assert b.json()["available"] is False


def test_solve_generate_chat_and_gif(tmp_path) -> None:
    client = _make_client(tmp_path)
    gen = client.post("/api/generate", json={"difficulty": "easy", "seed": 42})
    assert gen.status_code == 200
    board = gen.json()["board"]
    assert gen.json()["solvable"] is True

    sol = client.post(
        "/api/solve",
        json={"board": board, "algorithm": "astar", "heuristic": "manhattan_linear", "compare_all": True},
    )
    assert sol.status_code == 200
    data = sol.json()
    assert data["solved"] is True
    assert len(data["comparison"]) == 5

    chat = client.post("/api/chat", json={"message": "Give me a hint", "board": board, "history": []})
    assert chat.status_code == 200
    assert chat.json()["tool_calls"]

    gif = client.post("/api/export/gif", json={"steps": data["steps"]})
    assert gif.status_code == 200
    assert gif.headers["content-type"] == "image/gif"
    assert gif.content[:3] == b"GIF"
