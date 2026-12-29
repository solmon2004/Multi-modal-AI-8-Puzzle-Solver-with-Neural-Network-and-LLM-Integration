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
  const pad = 10;
  const gap = 8;
  const inner = size - pad * 2;
  const cell = (inner - gap * 2) / 3;
  const isGoal = goalBoard.every((v, i) => board[i] === v);
  const blankIdx = board.indexOf(0);
  const blankR = Math.floor(blankIdx / 3);
  const blankC = blankIdx % 3;

  return (
    <div
      className={`relative rounded-2xl border p-2.5 transition-colors duration-300 ${
        isGoal
          ? "border-emerald-400/70 bg-emerald-950/30 shadow-lg shadow-emerald-500/15"
          : "border-slate-700/80 bg-slate-950/85"
      }`}
      style={{ width: size, height: size }}
    >
      {/* Background empty slot markers */}
      <div className="grid h-full w-full grid-cols-3 grid-rows-3 gap-2">
        {Array.from({ length: 9 }).map((_, i) => (
          <div key={i} className="rounded-xl bg-slate-900/60 ring-1 ring-slate-800/70" />
        ))}
      </div>

      {/* Keyed absolute tiles for smooth sliding animation */}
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

        let colorCls = "bg-slate-800 border-slate-600/80 text-slate-100";
        if (isGoal) {
          colorCls = "bg-emerald-500/90 border-emerald-300/70 text-slate-950";
        } else if (isMoved) {
          colorCls = "bg-cyan-500 border-cyan-200/80 text-slate-950 shadow-cyan-500/30";
        } else if (dist === 0) {
          colorCls = "bg-emerald-900/55 border-emerald-500/50 text-emerald-100";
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
            className={`absolute left-0 top-0 flex flex-col items-center justify-center rounded-xl border text-3xl font-bold shadow-md transition-all duration-200 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:brightness-115 hover:ring-2 hover:ring-cyan-400/70"
                : "cursor-default"
            }`}
            aria-label={`Tile ${val}`}
          >
            <span>{val}</span>
            {showDistances && !isGoal && (
              <span
                className={`absolute bottom-1.5 right-2 font-mono text-[10px] font-semibold ${
                  isMoved ? "text-slate-900" : dist === 0 ? "text-emerald-300" : "text-slate-400"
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
