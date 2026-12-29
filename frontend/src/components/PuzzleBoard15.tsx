import React from "react";

const GOAL_15 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0];

interface PuzzleBoard15Props {
  board: number[];
  size?: number;
  movedTile?: number | null;
  interactive?: boolean;
  onTileClick?: (tile: number) => void;
}

export const PuzzleBoard15: React.FC<PuzzleBoard15Props> = ({
  board,
  size = 312,
  movedTile = null,
  interactive = false,
  onTileClick,
}) => {
  const pad = 12;
  const gap = 6;
  const inner = size - pad * 2;
  const cell = (inner - gap * 3) / 4;
  const isGoal = GOAL_15.every((v, i) => board[i] === v);
  const blankIdx = board.indexOf(0);
  const blankR = Math.floor(blankIdx / 4);
  const blankC = blankIdx % 4;

  return (
    <div
      className={`relative rounded-xl border p-3 transition-colors duration-300 ${
        isGoal ? "border-emerald-300 bg-emerald-50" : "border-slate-200 bg-slate-100"
      }`}
      style={{ width: size, height: size }}
    >
      <div className="grid h-full w-full grid-cols-4 grid-rows-4 gap-1.5">
        {Array.from({ length: 16 }).map((_, i) => (
          <div key={i} className="rounded-md bg-slate-200/60" />
        ))}
      </div>

      {Array.from({ length: 15 }, (_, k) => k + 1).map((val) => {
        const idx = board.indexOf(val);
        if (idx === -1) return null;
        const r = Math.floor(idx / 4);
        const c = idx % 4;
        const x = pad + c * (cell + gap);
        const y = pad + r * (cell + gap);
        const adjacent = Math.abs(r - blankR) + Math.abs(c - blankC) === 1;
        const inGoal = GOAL_15[idx] === val;
        const isMoved = movedTile === val;

        let colorCls = "bg-white border-slate-200 text-slate-900 shadow-[0_2px_0_#cbd5e1]";
        if (isGoal) colorCls = "bg-emerald-600 border-emerald-700 text-white shadow-[0_2px_0_#047857]";
        else if (isMoved) colorCls = "bg-blue-700 border-blue-800 text-white shadow-[0_2px_0_#1e3a8a]";
        else if (inGoal) colorCls = "bg-emerald-50 border-emerald-200 text-emerald-900 shadow-[0_2px_0_#a7f3d0]";

        return (
          <button
            key={val}
            type="button"
            disabled={!interactive || !adjacent}
            onClick={() => interactive && adjacent && onTileClick?.(val)}
            style={{ width: cell, height: cell, transform: `translate(${x}px, ${y}px)` }}
            className={`absolute left-0 top-0 flex items-center justify-center rounded-md border text-xl font-bold tabular-nums transition-all duration-150 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:border-blue-500 hover:bg-blue-50/40"
                : "cursor-default"
            }`}
            aria-label={`Tile ${val}`}
          >
            {val}
          </button>
        );
      })}
    </div>
  );
};
