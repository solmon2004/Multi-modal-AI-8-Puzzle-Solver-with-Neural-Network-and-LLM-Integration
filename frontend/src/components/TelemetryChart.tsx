import React from "react";
import type { SolveStep } from "../types";

interface TelemetryChartProps {
  steps: SolveStep[];
  activeStep: number;
  onSelectStep: (idx: number) => void;
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  steps,
  activeStep,
  onSelectStep,
}) => {
  if (steps.length < 2) return null;

  const w = 440;
  const h = 128;
  const padL = 30;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const maxY = Math.max(1, ...steps.map((s) => Math.max(s.f, s.g, s.h)));
  const xFor = (i: number) => padL + (i / (steps.length - 1)) * innerW;
  const yFor = (val: number) => padT + innerH - (val / maxY) * innerH;

  const pathFor = (fn: (s: SolveStep) => number) =>
    steps.map((s, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(fn(s)).toFixed(1)}`).join(" ");

  const curX = xFor(activeStep);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="font-semibold uppercase tracking-wider text-slate-400">
          Heuristic Trace
        </span>
        <div className="flex items-center gap-3 font-mono text-[10px]">
          <span className="text-cyan-400">● g(n)</span>
          <span className="text-emerald-400">● h(n)</span>
          <span className="text-amber-400">● f(n)=g+h</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full cursor-pointer">
        {[0, 0.5, 1].map((t) => {
          const val = Math.round(t * maxY);
          const y = yFor(val);
          return (
            <g key={t}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#1e293b" strokeWidth="1" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fill="#64748b" fontSize="9">
                {val}
              </text>
            </g>
          );
        })}
        <path d={pathFor((s) => s.f)} fill="none" stroke="#f59e0b" strokeWidth="2" />
        <path d={pathFor((s) => s.g)} fill="none" stroke="#22d3ee" strokeWidth="1.8" />
        <path d={pathFor((s) => s.h)} fill="none" stroke="#10b981" strokeWidth="1.8" />
        <line
          x1={curX}
          x2={curX}
          y1={padT}
          y2={h - padB}
          stroke="#f8fafc"
          strokeDasharray="3 3"
          strokeOpacity="0.6"
        />
        {steps.map((s, i) => (
          <circle
            key={i}
            cx={xFor(i)}
            cy={yFor(s.h)}
            r={i === activeStep ? 4.2 : 2.3}
            fill={i === activeStep ? "#f8fafc" : "#10b981"}
            onClick={() => onSelectStep(i)}
          />
        ))}
        <text x={padL} y={h - 5} fill="#64748b" fontSize="9">
          step 0
        </text>
        <text x={w - padR} y={h - 5} textAnchor="end" fill="#64748b" fontSize="9">
          step {steps.length - 1}
        </text>
      </svg>
    </div>
  );
};
