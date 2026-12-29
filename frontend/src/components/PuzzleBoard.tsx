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
      className={`relative rounded-lg border p-3 transition-colors duration-300 ${
        isGoal
          ? "border-[#5a9c7d]/80 bg-[#0d1612] shadow-[inset_0_0_0_1px_rgba(90,156,125,0.22)]"
          : "border-[#c9a45c]/35 bg-[#0a090d] shadow-[inset_0_0_0_1px_rgba(201,164,92,0.1)]"
      }`}
      style={{ width: size, height: size }}
    >
      <div className="grid h-full w-full grid-cols-3 grid-rows-3 gap-2">
        {Array.from({ length: 9 }).map((_, i) => (
          <div key={i} className="rounded-md bg-[#121016] ring-1 ring-[#25211c]" />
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

        let colorCls =
          "bg-[#1d1921] border-[#3d342b] text-[#f4efe6] shadow-[inset_0_1px_0_rgba(244,239,230,0.08)]";
        if (isGoal) {
          colorCls = "bg-[#4f8f70] border-[#80bda0]/70 text-[#0c120f]";
        } else if (isMoved) {
          colorCls = "bg-[#c9a45c] border-[#e8cfa0] text-[#141009]";
        } else if (dist === 0) {
          colorCls = "bg-[#1a2b23] border-[#5a9c7d]/55 text-[#d7eee2]";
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
            className={`font-display absolute left-0 top-0 flex flex-col items-center justify-center rounded-md border text-[2.2rem] font-bold leading-none transition-all duration-200 ease-out ${colorCls} ${
              interactive && adjacent
                ? "cursor-pointer hover:border-[#c9a45c] hover:brightness-110"
                : "cursor-default"
            }`}
            aria-label={`Tile ${val}`}
          >
            <span>{val}</span>
            {showDistances && !isGoal && (
              <span
                className={`font-sans absolute bottom-1.5 right-2 text-[10px] font-medium tabular-nums ${
                  isMoved ? "text-[#1e170c]" : dist === 0 ? "text-[#8cc8aa]" : "text-[#9e9587]"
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
