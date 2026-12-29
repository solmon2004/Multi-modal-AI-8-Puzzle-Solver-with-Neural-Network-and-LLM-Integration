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
      className={`relative rounded-lg border p-3 transition-colors duration-300 ${
        isGoal
          ? "border-[#5a9c7d]/80 bg-[#0d1612] shadow-[inset_0_0_0_1px_rgba(90,156,125,0.22)]"
          : "border-[#c9a45c]/35 bg-[#0a090d] shadow-[inset_0_0_0_1px_rgba(201,164,92,0.1)]"
      }`}
      style={{ width: size, height: size }}
    >
      <div className="grid h-full w-full grid-cols-4 grid-rows-4 gap-1.5">
        {Array.from({ length: 16 }).map((_, i) => (
          <div key={i} className="rounded bg-[#121016] ring-1 ring-[#25211c]" />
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

        let colorCls =
          "bg-[#1d1921] border-[#3d342b] text-[#f4efe6] shadow-[inset_0_1px_0_rgba(244,239,230,0.08)]";
        if (isGoal) colorCls = "bg-[#4f8f70] border-[#80bda0]/70 text-[#0c120f]";
        else if (isMoved) colorCls = "bg-[#c9a45c] border-[#e8cfa0] text-[#141009]";
        else if (inGoal) colorCls = "bg-[#1a2b23] border-[#5a9c7d]/55 text-[#d7eee2]";

        return (
          <button
            key={val}
            type="button"
            disabled={!interactive || !adjacent}
            onClick={() => interactive && adjacent && onTileClick?.(val)}
            style={{ width: cell, height: cell, transform: `translate(${x}px, ${y}px)` }}
            className={`font-display absolute left-0 top-0 flex items-center justify-center rounded border text-2xl font-bold leading-none transition-all duration-150 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:border-[#c9a45c] hover:brightness-110"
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
