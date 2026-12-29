import React, { useRef, useState } from "react";

interface CornerEditorProps {
  imageUrl: string;
  corners: number[][];
  imageWidth: number;
  imageHeight: number;
  onChange: (nextCorners: number[][]) => void;
}

const LABELS = ["TL", "TR", "BR", "BL"];

export const CornerEditor: React.FC<CornerEditorProps> = ({
  imageUrl,
  corners,
  imageWidth,
  imageHeight,
  onChange,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [dragging, setDragging] = useState<number | null>(null);

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragging === null || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(imageWidth, ((e.clientX - rect.left) / rect.width) * imageWidth));
    const y = Math.max(0, Math.min(imageHeight, ((e.clientY - rect.top) / rect.height) * imageHeight));
    const updated = corners.map((pt, i) => (i === dragging ? [Math.round(x), Math.round(y)] : pt));
    onChange(updated);
  };

  const pointsAttr = corners.map((pt) => `${pt[0]},${pt[1]}`).join(" ");
  const r = Math.max(7, Math.round(Math.max(imageWidth, imageHeight) * 0.025));

  return (
    <div className="relative overflow-hidden rounded-xl border border-slate-700/80 bg-slate-950">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${imageWidth} ${imageHeight}`}
        className="block max-h-[300px] w-full touch-none select-none"
        onPointerMove={handlePointerMove}
        onPointerUp={() => setDragging(null)}
        onPointerLeave={() => setDragging(null)}
      >
        <image href={imageUrl} x={0} y={0} width={imageWidth} height={imageHeight} />
        <polygon
          points={pointsAttr}
          fill="rgba(34, 211, 238, 0.14)"
          stroke="#22d3ee"
          strokeWidth={Math.max(2, imageWidth * 0.008)}
        />
        {corners.map((pt, idx) => (
          <g
            key={idx}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture?.(e.pointerId);
              setDragging(idx);
            }}
            className="cursor-grab active:cursor-grabbing"
          >
            <circle
              cx={pt[0]}
              cy={pt[1]}
              r={r}
              fill="#0ea5e9"
              stroke="#f8fafc"
              strokeWidth={Math.max(2, r * 0.28)}
            />
            <text
              x={pt[0]}
              y={pt[1] + r * 0.36}
              textAnchor="middle"
              fill="#020617"
              fontSize={r * 0.9}
              fontWeight="bold"
            >
              {LABELS[idx]}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};
