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
  const pad = 10;
  const gap = 6;
  const inner = size - pad * 2;
  const cell = (inner - gap * 3) / 4;
  const isGoal = GOAL_15.every((v, i) => board[i] === v);
  const blankIdx = board.indexOf(0);
  const blankR = Math.floor(blankIdx / 4);
  const blankC = blankIdx % 4;

  return (
    <div
      className={`relative rounded-2xl border p-2.5 transition-colors duration-300 ${
        isGoal
          ? "border-emerald-400/70 bg-emerald-950/30 shadow-lg shadow-emerald-500/15"
          : "border-slate-700/80 bg-slate-950/85"
      }`}
      style={{ width: size, height: size }}
    >
      <div className="grid h-full w-full grid-cols-4 grid-rows-4 gap-1.5">
        {Array.from({ length: 16 }).map((_, i) => (
          <div key={i} className="rounded-lg bg-slate-900/60 ring-1 ring-slate-800/70" />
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

        let colorCls = "bg-slate-800 border-slate-600/80 text-slate-100";
        if (isGoal) colorCls = "bg-emerald-500/90 border-emerald-300/70 text-slate-950";
        else if (isMoved) colorCls = "bg-cyan-500 border-cyan-200/80 text-slate-950";
        else if (inGoal) colorCls = "bg-emerald-900/55 border-emerald-500/50 text-emerald-100";

        return (
          <button
            key={val}
            type="button"
            disabled={!interactive || !adjacent}
            onClick={() => interactive && adjacent && onTileClick?.(val)}
            style={{ width: cell, height: cell, transform: `translate(${x}px, ${y}px)` }}
            className={`absolute left-0 top-0 flex items-center justify-center rounded-lg border text-xl font-bold shadow-md transition-all duration-150 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:brightness-115 hover:ring-2 hover:ring-cyan-400/70"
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
