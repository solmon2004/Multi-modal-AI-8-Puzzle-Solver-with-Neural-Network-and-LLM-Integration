import React from "react";

const DEFAULT_GOAL = [1, 2, 3, 4, 5, 6, 7, 8, 0];

interface PuzzleBoardProps {
  board: number[];
  goalBoard?: number[];
  size?: number;
  movedTile?: number | null;
  interactive?: boolean;
  onTileClick?: (tile: number) => void;
  showDistances?: boolean;
}

function tileManhattan(tile: number, idx: number, goal: number[]): number {
  if (tile === 0) return 0;
  const gi = goal.indexOf(tile);
  const r = Math.floor(idx / 3);
  const c = idx % 3;
  const gr = Math.floor(gi / 3);
  const gc = gi % 3;
  return Math.abs(r - gr) + Math.abs(c - gc);
}

export const PuzzleBoard: React.FC<PuzzleBoardProps> = ({
  board,
  goalBoard = DEFAULT_GOAL,
  size = 276,
  movedTile = null,
  interactive = false,
  onTileClick,
  showDistances = false,
}) => {
  const pad = 12;
  const gap = 8;
  const inner = size - pad * 2;
  const cell = (inner - gap * 2) / 3;
  const isGoal = goalBoard.every((v, i) => board[i] === v);
  const blankIdx = board.indexOf(0);
  const blankR = Math.floor(blankIdx / 3);
  const blankC = blankIdx % 3;

  return (
    <div
      className={`relative rounded-xl border p-3 transition-colors duration-300 ${
        isGoal
          ? "border-emerald-300 bg-emerald-50"
          : "border-slate-200 bg-slate-100"
      }`}
      style={{ width: size, height: size }}
    >
      <div className="grid h-full w-full grid-cols-3 grid-rows-3 gap-2">
        {Array.from({ length: 9 }).map((_, i) => (
          <div key={i} className="rounded-lg bg-slate-200/60" />
        ))}
      </div>

      {[1, 2, 3, 4, 5, 6, 7, 8].map((val) => {
        const idx = board.indexOf(val);
        if (idx === -1) return null;
        const r = Math.floor(idx / 3);
        const c = idx % 3;
        const x = pad + c * (cell + gap);
        const y = pad + r * (cell + gap);
        const dist = tileManhattan(val, idx, goalBoard);
        const adjacent = Math.abs(r - blankR) + Math.abs(c - blankC) === 1;
        const isMoved = movedTile === val;

        let colorCls = "bg-white border-slate-200 text-slate-900 shadow-[0_2px_0_#cbd5e1]";
        if (isGoal) {
          colorCls = "bg-emerald-600 border-emerald-700 text-white shadow-[0_2px_0_#047857]";
        } else if (isMoved) {
          colorCls = "bg-blue-700 border-blue-800 text-white shadow-[0_2px_0_#1e3a8a]";
        } else if (dist === 0) {
          colorCls = "bg-emerald-50 border-emerald-200 text-emerald-900 shadow-[0_2px_0_#a7f3d0]";
        }

        return (
          <button
            key={val}
            type="button"
            disabled={!interactive || !adjacent}
            onClick={() => interactive && adjacent && onTileClick?.(val)}
            style={{
              width: cell,
              height: cell,
              transform: `translate(${x}px, ${y}px)`,
            }}
            className={`absolute left-0 top-0 flex flex-col items-center justify-center rounded-lg border text-3xl font-bold tabular-nums transition-all duration-200 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:border-blue-500 hover:bg-blue-50/40"
                : "cursor-default"
            }`}
            aria-label={`Tile ${val}`}
          >
            <span>{val}</span>
            {showDistances && !isGoal && (
              <span
                className={`absolute bottom-1 right-1.5 text-[10px] font-medium tabular-nums ${
                  isMoved ? "text-blue-100" : dist === 0 ? "text-emerald-700" : "text-slate-400"
                }`}
              >
                d={dist}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
};
