"""Multi-turn Gemini Function-Calling tutor grounded in the deterministic solver."""

from __future__ import annotations

import time
from typing import Any

from ..solver import (
    GOAL_STATE,
    MOVE_NAMES,
    board_to_str,
    compare_algorithms,
    count_inversions,
    is_solvable,
    is_valid_permutation,
    linear_conflict_count,
    manhattan_distance,
    parse_board,
    solve_astar,
    solve_bfs,
    solve_idastar,
)
from ..solver.state import apply_tile_slide
from .client import GeminiClient

SYSTEM_INSTRUCTION = (
    "You are an expert 8-Puzzle AI Tutor integrated into a neuro-symbolic solver. "
    "NEVER guess or hallucinate puzzle moves or solvability — ALWAYS call the provided tools "
    "to inspect the board, check parity, compute optimal solutions, compare algorithms, or give hints. "
    "Keep explanations concise, insightful, and grounded in exact tool numbers (g, h, inversions, nodes expanded). "
    "Move notation refers to the direction the NUMBERED TILE slides into the blank space."
)


class PuzzleTutor:
    """Executes tool-grounded multi-turn conversations with Gemini or offline fallback."""

    def __init__(self, gemini_client: GeminiClient, max_tool_rounds: int = 5) -> None:
        self.client = gemini_client
        self.max_tool_rounds = max_tool_rounds

    def _build_tools(self, current_board: list[int], goal_board: list[int] | None = None) -> dict[str, Any]:
        goal = parse_board(goal_board) if goal_board and len(goal_board) == 9 else GOAL_STATE

        def inspect_board() -> dict[str, Any]:
            b = parse_board(current_board)
            return {
                "board": list(b),
                "goal": list(goal),
                "ascii": board_to_str(b),
                "valid_permutation": is_valid_permutation(b),
                "inversions": count_inversions(b) if is_valid_permutation(b) else None,
                "solvable": is_solvable(b, goal=goal),
                "manhattan": manhattan_distance(b, goal=goal) if is_valid_permutation(b) else None,
                "linear_conflicts": linear_conflict_count(b, goal=goal) if is_valid_permutation(b) else None,
            }

        def check_solvability(board: list[int] | None = None) -> dict[str, Any]:
            target = parse_board(board or current_board)
            valid = is_valid_permutation(target)
            inv = count_inversions(target) if valid else -1
            goal_parity = "even" if count_inversions(goal) % 2 == 0 else "odd"
            solv = is_solvable(target, goal=goal) if valid else False
            return {
                "valid_permutation": valid,
                "inversions": inv,
                "parity": "even" if inv % 2 == 0 else "odd",
                "goal_parity": goal_parity,
                "solvable": solv,
                "explanation": (
                    f"Valid board with {inv} inversions ({'even' if inv % 2 == 0 else 'odd'} parity; goal requires {goal_parity})."
                    if valid
                    else "Invalid board: digits 0..8 must each appear exactly once."
                ),
            }

        def solve_with_algorithm(algorithm: str = "astar", heuristic: str = "manhattan_linear") -> dict[str, Any]:
            algo = algorithm.lower()
            if algo == "bfs":
                res = solve_bfs(current_board, max_nodes=120_000, goal=goal)
            elif algo == "idastar":
                res = solve_idastar(current_board, heuristic=heuristic, max_nodes=800_000, goal=goal)
            else:
                res = solve_astar(current_board, heuristic=heuristic, max_nodes=300_000, goal=goal)
            return {
                "solved": res.solved,
                "status": res.status,
                "algorithm": res.algorithm,
                "heuristic": res.heuristic,
                "goal": list(goal),
                "solution_length": res.solution_length,
                "moves": res.moves,
                "moved_tiles": res.moved_tiles,
                "nodes_expanded": res.nodes_expanded,
                "runtime_ms": round(res.runtime_ms, 3),
                "effective_branching_factor": round(res.effective_branching_factor, 3),
            }

        def compare_all_algorithms() -> dict[str, Any]:
            return {"comparison": compare_algorithms(current_board, goal=goal)}

        def get_hint() -> dict[str, Any]:
            res = solve_astar(current_board, heuristic="manhattan_linear", goal=goal)
            if not res.solvable:
                return {"hint": None, "reason": res.error or "Board is unsolvable."}
            if not res.solved:
                return {"hint": None, "reason": res.status}
            if res.solution_length == 0:
                return {"hint": "Board is already solved!", "remaining_moves": 0}
            first_step = res.steps[1]
            return {
                "recommended_tile": first_step.moved_tile,
                "direction": first_step.move,
                "description": first_step.description,
                "remaining_optimal_moves": res.solution_length,
                "heuristic_before": res.steps[0].h,
                "heuristic_after": first_step.h,
            }

        def explain_step(step_index: int) -> dict[str, Any]:
            res = solve_astar(current_board, heuristic="manhattan_linear", goal=goal)
            if not res.solved:
                return {"error": res.error or res.status}
            if step_index < 0 or step_index >= len(res.steps):
                return {"error": f"step_index must be in 0..{len(res.steps) - 1}"}
            st = res.steps[step_index]
            prev = res.steps[step_index - 1] if step_index > 0 else st
            return {
                "step_index": st.index,
                "total_steps": res.solution_length,
                "description": st.description,
                "g": st.g,
                "h_before": prev.h,
                "h_after": st.h,
                "f": st.f,
                "linear_conflicts_before": prev.linear_conflicts,
                "linear_conflicts_after": st.linear_conflicts,
                "board": st.board,
            }

        def validate_user_move(tile: int) -> dict[str, Any]:
            try:
                cur = parse_board(current_board)
                nxt, direction = apply_tile_slide(cur, int(tile))
            except Exception as exc:
                return {"legal": False, "error": str(exc)}
            before_res = solve_astar(cur, heuristic="manhattan_linear", goal=goal)
            after_res = solve_astar(nxt, heuristic="manhattan_linear", goal=goal)
            return {
                "legal": True,
                "moved_tile": int(tile),
                "direction": direction,
                "description": f"Slide tile {tile} {MOVE_NAMES[direction]}",
                "optimal_before": before_res.solution_length if before_res.solved else None,
                "optimal_after": after_res.solution_length if after_res.solved else None,
                "is_optimal_move": (
                    before_res.solved and after_res.solved and after_res.solution_length == before_res.solution_length - 1
                ),
            }

        return {
            "inspect_board": inspect_board,
            "check_solvability": check_solvability,
            "solve_with_algorithm": solve_with_algorithm,
            "compare_all_algorithms": compare_all_algorithms,
            "get_hint": get_hint,
            "explain_step": explain_step,
            "validate_user_move": validate_user_move,
        }

    def _offline_reply(self, message: str, board: list[int], goal: list[int] | None = None) -> dict[str, Any]:
        tools = self._build_tools(board, goal_board=goal)
        lower = message.lower()
        calls: list[dict[str, Any]] = []

        if "compar" in lower or "algo" in lower or "bfs" in lower or "ida" in lower:
            out = tools["compare_all_algorithms"]()
            calls.append({"name": "compare_all_algorithms", "args": {}, "summary": "Ran BFS / A* / IDA*"})
            lines = [
                f"- **{r['label']}**: {r['nodes_expanded']:,} nodes expanded, {r['runtime_ms']:.2f} ms ({r['status']})"
                for r in out["comparison"]
            ]
            reply = "Offline solver comparison (set `GEMINI_API_KEY` for conversational analysis):\n" + "\n".join(lines)
        elif "solv" in lower or "parity" in lower or "invers" in lower:
            out = tools["check_solvability"]()
            calls.append({"name": "check_solvability", "args": {}, "summary": out["explanation"]})
            reply = (
                f"Inversion count is **{out['inversions']}** ({out['parity']} parity) → "
                f"**{'Solvable' if out['solvable'] else 'Unsolvable'}**."
            )
        else:
            out = tools["get_hint"]()
            calls.append({"name": "get_hint", "args": {}, "summary": out.get("description") or out.get("reason", "")})
            if out.get("recommended_tile") is not None:
                reply = (
                    f"**Optimal hint**: {out['description']} "
                    f"({out['remaining_optimal_moves']} optimal moves left; "
                    f"heuristic {out['heuristic_before']} → {out['heuristic_after']})."
                )
            else:
                reply = str(out.get("hint") or out.get("reason") or "Unable to compute hint.")

        return {
            "reply": reply,
            "tool_calls": calls,
            "mode": "offline_fallback",
            "model": None,
            "total_tokens": 0,
            "latency_ms": 0.0,
        }

    def chat(
        self,
        message: str,
        board: list[int],
        history: list[dict[str, str]] | None = None,
        goal: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run a grounded tool-calling tutor turn."""
        if not self.client.enabled:
            return self._offline_reply(message, board, goal=goal)

        from google.genai import types

        t0 = time.perf_counter()
        target_goal = list(parse_board(goal)) if goal and len(goal) == 9 else list(GOAL_STATE)
        tool_map = self._build_tools(board, goal_board=target_goal)
        declarations = [
            types.FunctionDeclaration(
                name="inspect_board",
                description="Inspect the current 8-puzzle board layout, validity, inversion count, Manhattan distance, and linear conflicts.",
            ),
            types.FunctionDeclaration(
                name="check_solvability",
                description="Check whether the current board (or an optional 9-element board) is solvable via inversion parity.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "board": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Optional flat 9-element board; omit to check current board.",
                        }
                    },
                },
            ),
            types.FunctionDeclaration(
                name="solve_with_algorithm",
                description="Solve the current board optimally using BFS, A*, or IDA*.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "algorithm": {"type": "string", "enum": ["bfs", "astar", "idastar"]},
                        "heuristic": {"type": "string", "enum": ["misplaced", "manhattan", "manhattan_linear"]},
                    },
                },
            ),
            types.FunctionDeclaration(
                name="compare_all_algorithms",
                description="Benchmark BFS, A* (3 heuristics), and IDA* on the current board.",
            ),
            types.FunctionDeclaration(
                name="get_hint",
                description="Return the single next optimal move and remaining distance without spoiling the entire path.",
            ),
            types.FunctionDeclaration(
                name="explain_step",
                description="Return exact state and heuristic telemetry for a step index along the optimal solution path.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"step_index": {"type": "integer"}},
                    "required": ["step_index"],
                },
            ),
            types.FunctionDeclaration(
                name="validate_user_move",
                description="Check whether sliding a specific tile number is legal and whether it preserves optimality.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"tile": {"type": "integer"}},
                    "required": ["tile"],
                },
            ),
        ]

        contents: list[Any] = []
        for turn in (history or [])[-8:]:
            role = "model" if turn.get("role") == "assistant" else "user"
            text = str(turn.get("content", "")).strip()
            if text:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        user_prompt = f"Current board (row-major, 0=blank): {board}\nTarget goal: {target_goal}\nUser message: {message}"
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[types.Tool(function_declarations=declarations)],
            temperature=self.client.settings.temperature,
        )

        tool_logs: list[dict[str, Any]] = []
        total_tokens = 0
        model = self.client.settings.model

        try:
            for _ in range(self.max_tool_rounds):
                response = self.client._call_with_retry(
                    lambda: self.client.sdk_client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    )
                )
                _, _, tok = self.client._usage_tokens(response)
                total_tokens += tok

                f_calls = getattr(response, "function_calls", None) or []
                if not f_calls:
                    reply_text = getattr(response, "text", None) or "Done."
                    return {
                        "reply": reply_text,
                        "tool_calls": tool_logs,
                        "mode": "gemini_live",
                        "model": model,
                        "total_tokens": total_tokens,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

                cand_content = response.candidates[0].content
                contents.append(cand_content)

                response_parts: list[Any] = []
                for call in f_calls:
                    name = call.name
                    args = dict(call.args) if call.args else {}
                    fn = tool_map.get(name)
                    if fn is None:
                        result: dict[str, Any] = {"error": f"Unknown tool: {name}"}
                    else:
                        try:
                            result = fn(**args)
                        except Exception as exc:
                            result = {"error": str(exc)}
                    tool_logs.append(
                        {
                            "name": name,
                            "args": args,
                            "summary": str(result.get("description") or result.get("explanation") or result.get("status") or "ok")[:120],
                        }
                    )
                    response_parts.append(types.Part.from_function_response(name=name, response=result))
                contents.append(types.Content(role="user", parts=response_parts))

            return {
                "reply": "Reached the maximum tool-call rounds. Try asking a more specific question.",
                "tool_calls": tool_logs,
                "mode": "gemini_live",
                "model": model,
                "total_tokens": total_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            fallback = self._offline_reply(message, board, goal=target_goal)
            fallback["reply"] = f"Gemini call failed ({exc}). Showing deterministic fallback:\n\n{fallback['reply']}"
            fallback["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return fallback
