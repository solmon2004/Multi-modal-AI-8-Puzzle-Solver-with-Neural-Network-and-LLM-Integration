"""Pydantic schemas for Gemini Structured Outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VisionBoardVerification(BaseModel):
    grid: list[int] = Field(
        description="Row-major 9-element list of digits 0..8 where 0 represents the blank tile.",
        min_length=9,
        max_length=9,
    )
    cell_confidence: list[float] = Field(
        description="Per-cell confidence score between 0.0 and 1.0.",
        min_length=9,
        max_length=9,
    )
    uncertain_cells: list[int] = Field(
        default_factory=list,
        description="Zero-based cell indices (0..8) that were blurry, occluded, or ambiguous.",
    )
    is_actually_unsolvable: bool = Field(
        default=False,
        description="True if the image genuinely shows an odd-parity unsolvable permutation.",
    )
    reasoning: str = Field(
        description="Brief explanation of any cells corrected or verified.",
    )


class MoveExplanation(BaseModel):
    headline: str = Field(description="Short title for this move (5-10 words).")
    explanation: str = Field(
        description="Clear pedagogical explanation strictly referencing the provided heuristic deltas."
    )
    strategic_goal: str = Field(
        description="High-level sub-goal advanced by this move (e.g., placing tile 1, resolving linear conflict)."
    )


class DirectSolveAttempt(BaseModel):
    moves: list[str] = Field(
        description="Sequence of tile-slide directions ('U', 'D', 'L', 'R') from start to goal (1,2,3,4,5,6,7,8,0)."
    )
    reasoning: str = Field(default="", description="Brief reasoning summary.")
