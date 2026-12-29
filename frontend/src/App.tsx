import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Camera,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Download,
  Eye,
  Flame,
  Gamepad2,
  Grid3x3,
  Image as ImageIcon,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  RotateCw,
  Send,
  ShieldAlert,
  Sparkles,
  Upload,
  Wrench,
} from "lucide-react";
import {
  explainMove,
  exportSolutionGif,
  extractBoardImage,
  fetchBenchmarks,
  fetchHealth,
  fetchSamples,
  generateBoard,
  generateBoard15,
  sendChatMessage,
  solveBoard,
  solveBoard15,
} from "./api";
import { CornerEditor } from "./components/CornerEditor";
import { PuzzleBoard } from "./components/PuzzleBoard";
import { PuzzleBoard15 } from "./components/PuzzleBoard15";
import { TelemetryChart } from "./components/TelemetryChart";
import type {
  BenchmarksPayload,
  ChatMessage,
  ExtractionResult,
  HealthStatus,
  MoveExplanation,
  SampleItem,
  Solve15Result,
  SolveResult,
} from "./types";

type TabId = "vision" | "tutor" | "puzzle15" | "benchmarks" | "system";

type GoalPreset = "standard" | "spiral";

const DEFAULT_BOARD = [2, 0, 3, 7, 4, 5, 8, 1, 6];
const GOAL_PRESETS: Record<GoalPreset, number[]> = {
  standard: [1, 2, 3, 4, 5, 6, 7, 8, 0],
  spiral: [1, 2, 3, 8, 0, 4, 7, 6, 5],
};

function countInversions(b: number[]): number {
  const tiles = b.filter((x) => x !== 0);
  let inv = 0;
  for (let i = 0; i < tiles.length; i++) {
    for (let j = i + 1; j < tiles.length; j++) {
      if (tiles[i] > tiles[j]) inv++;
    }
  }
  return inv;
}

export default function App() {
  const [tab, setTab] = useState<TabId>("vision");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksPayload | null>(null);

  // Vision extraction state
  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [selectedBlob, setSelectedBlob] = useState<Blob | null>(null);
  const [rotationDeg, setRotationDeg] = useState<number>(0);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [decoderMode, setDecoderMode] = useState<"hybrid" | "hungarian" | "naive">("hybrid");
  const [useGemini, setUseGemini] = useState(true);
  const [autoOrient, setAutoOrient] = useState(true);
  const [showGradcam, setShowGradcam] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.85);
  const [extracting, setExtracting] = useState(false);
  const [extraction, setExtraction] = useState<ExtractionResult | null>(null);
  const [manualCorners, setManualCorners] = useState<number[][] | null>(null);
  const [editCorners, setEditCorners] = useState(false);
  const [visionError, setVisionError] = useState<string | null>(null);

  // Webcam state
  const [webcamActive, setWebcamActive] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Solver playback state
  const [goalPreset, setGoalPreset] = useState<GoalPreset>("standard");
  const targetGoal = GOAL_PRESETS[goalPreset];
  const [solveAlgo, setSolveAlgo] = useState<"astar" | "idastar" | "bfs">("astar");
  const [solveHeuristic, setSolveHeuristic] = useState<"manhattan_linear" | "manhattan" | "misplaced">(
    "manhattan_linear"
  );
  const [solving, setSolving] = useState(false);
  const [solveResult, setSolveResult] = useState<SolveResult | null>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(520);
  const [showDistances, setShowDistances] = useState(false);
  const [stepNote, setStepNote] = useState<MoveExplanation | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [exportingGif, setExportingGif] = useState(false);

  // Interactive Play & Tutor state
  const [playBoard, setPlayBoard] = useState<number[]>(DEFAULT_BOARD);
  const [playMoves, setPlayMoves] = useState(0);
  const [chatInput, setChatInput] = useState("");
  const [chatting, setChatting] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      content:
        "I am grounded in the deterministic A* / IDA* solver via tool calling. Slide tiles or ask for a hint, solvability check, or algorithm comparison.",
    },
  ]);

  // 15-Puzzle (4x4) state
  const [board15, setBoard15] = useState<number[]>([
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 12, 13, 14, 11, 15,
  ]);
  const [res15, setRes15] = useState<Solve15Result | null>(null);
  const [step15, setStep15] = useState(0);
  const [solving15, setSolving15] = useState(false);
  const [playing15, setPlaying15] = useState(false);
  const [err15, setErr15] = useState<string | null>(null);

  const loadMeta = useCallback(async () => {
    try {
      const [h, s, b] = await Promise.all([fetchHealth(), fetchSamples(), fetchBenchmarks()]);
      setHealth(h);
      setSamples(s);
      setBenchmarks(b);
      setConfThreshold(h.confidence_threshold);
    } catch {
      // Backend might be starting up
    }
  }, []);

  useEffect(() => {
    void loadMeta();
  }, [loadMeta]);

  useEffect(() => {
    if (!playing || !solveResult?.steps.length) return;
    const timer = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev + 1 >= solveResult.steps.length) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [playing, speedMs, solveResult]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (tab !== "vision" || !solveResult?.steps.length) return;
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowRight") setStepIdx((p) => Math.min(solveResult.steps.length - 1, p + 1));
      if (e.key === "ArrowLeft") setStepIdx((p) => Math.max(0, p - 1));
      if (e.key === " ") {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab, solveResult]);

  useEffect(() => {
    if (!playing15 || !res15?.steps.length) return;
    const t = window.setInterval(() => {
      setStep15((prev) => {
        if (prev + 1 >= res15.steps.length) {
          setPlaying15(false);
          return prev;
        }
        return prev + 1;
      });
    }, 360);
    return () => window.clearInterval(t);
  }, [playing15, res15]);

  const stopWebcam = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setWebcamActive(false);
  }, []);

  useEffect(() => stopWebcam, [stopWebcam]);

  const runSolve = useCallback(
    async (
      board: number[],
      algo = solveAlgo,
      heuristic = solveHeuristic,
      goalOverride: number[] = targetGoal
    ) => {
      setSolving(true);
      setPlaying(false);
      setStepNote(null);
      try {
        const res = await solveBoard(board, algo, heuristic, true, goalOverride);
        setSolveResult(res);
        setStepIdx(0);
      } catch (err) {
        setVisionError(err instanceof Error ? err.message : "Failed to solve board.");
      } finally {
        setSolving(false);
      }
    },
    [solveAlgo, solveHeuristic, targetGoal]
  );

  const runExtraction = useCallback(
    async (blob: Blob, cornersOverride?: number[][] | null) => {
      setExtracting(true);
      setVisionError(null);
      setPlaying(false);
      setStepNote(null);
      try {
        const ext = await extractBoardImage(blob, {
          decoderMode,
          useGemini,
          includeGradcam: true,
          confidenceThreshold: confThreshold,
          corners: cornersOverride ?? null,
          goal: targetGoal,
          autoOrient,
        });
        setExtraction(ext);
        setManualCorners(ext.corners);
        setPlayBoard(ext.final_board);
        setPlayMoves(0);
        if (ext.is_valid_permutation) {
          await runSolve(ext.final_board, solveAlgo, solveHeuristic, targetGoal);
        } else {
          setSolveResult(null);
        }
      } catch (err) {
        setVisionError(err instanceof Error ? err.message : "Board extraction failed.");
      } finally {
        setExtracting(false);
      }
    },
    [decoderMode, useGemini, confThreshold, targetGoal, autoOrient, solveAlgo, solveHeuristic, runSolve]
  );

  const rotateImageBlob = async (blob: Blob, degrees: number): Promise<Blob> => {
    const norm = ((degrees % 360) + 360) % 360;
    if (norm === 0) return blob;
    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error("Could not decode image for rotation."));
        el.src = url;
      });
      const swap = norm === 90 || norm === 270;
      const canvas = document.createElement("canvas");
      canvas.width = swap ? img.naturalHeight : img.naturalWidth;
      canvas.height = swap ? img.naturalWidth : img.naturalHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas context unavailable.");
      ctx.translate(canvas.width / 2, canvas.height / 2);
      ctx.rotate((norm * Math.PI) / 180);
      ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
      return await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (out) => (out ? resolve(out) : reject(new Error("Failed to encode rotated image."))),
          "image/png"
        );
      });
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  const handleRotate = async (deltaDeg: number) => {
    if (!sourceBlob || extracting) return;
    const nextDeg = (((rotationDeg + deltaDeg) % 360) + 360) % 360;
    try {
      const rotated = await rotateImageBlob(sourceBlob, nextDeg);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(rotated));
      setSelectedBlob(rotated);
      setRotationDeg(nextDeg);
      setManualCorners(null);
      setEditCorners(false);
      await runExtraction(rotated, null);
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : "Image rotation failed.");
    }
  };

  const handleFileSelected = (file: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setSourceBlob(file);
    setSelectedBlob(file);
    setRotationDeg(0);
    setManualCorners(null);
    setEditCorners(false);
    void runExtraction(file, null);
  };

  const handleSampleClick = async (sample: SampleItem) => {
    setVisionError(null);
    try {
      const resp = await fetch(sample.url);
      const blob = await resp.blob();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(blob));
      setSourceBlob(blob);
      setSelectedBlob(blob);
      setRotationDeg(0);
      setManualCorners(null);
      setEditCorners(false);
      if (health?.classifier.ready) {
        await runExtraction(blob, null);
      } else {
        setPlayBoard(sample.board);
        setPlayMoves(0);
        await runSolve(sample.board);
      }
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : "Could not load sample image.");
    }
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      streamRef.current = stream;
      setWebcamActive(true);
      window.setTimeout(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      }, 60);
    } catch {
      setVisionError("Camera access denied or unavailable.");
    }
  };

  const captureWebcam = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      stopWebcam();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(blob));
      setSourceBlob(blob);
      setSelectedBlob(blob);
      setRotationDeg(0);
      setManualCorners(null);
      setEditCorners(false);
      void runExtraction(blob, null);
    }, "image/png");
  };

  const handleExplainCurrentStep = async () => {
    if (!solveResult || stepIdx <= 0) return;
    const prev = solveResult.steps[stepIdx - 1];
    const cur = solveResult.steps[stepIdx];
    if (!cur.move || cur.moved_tile === null) return;
    setExplaining(true);
    try {
      const note = await explainMove({
        board: prev.board,
        next_board: cur.board,
        move_dir: cur.move,
        moved_tile: cur.moved_tile,
        step_index: cur.index,
        total_steps: solveResult.solution_length,
        g: cur.g,
        h_before: prev.h,
        h_after: cur.h,
        conflict_before: prev.linear_conflicts,
        conflict_after: cur.linear_conflicts,
      });
      setStepNote(note);
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : "Failed to explain move.");
    } finally {
      setExplaining(false);
    }
  };

  const handleExportGif = async () => {
    if (!solveResult?.steps.length) return;
    setExportingGif(true);
    try {
      const blob = await exportSolutionGif(solveResult.steps, targetGoal);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "multimodal-ai-8-puzzle-solution.gif";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : "Failed to export GIF.");
    } finally {
      setExportingGif(false);
    }
  };

  const handleExportJson = () => {
    if (!solveResult) return;
    const blob = new Blob([JSON.stringify({ extraction, solution: solveResult }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "multimodal-ai-8-puzzle-trace.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePlayTileClick = (tile: number) => {
    const blankIdx = playBoard.indexOf(0);
    const tileIdx = playBoard.indexOf(tile);
    if (blankIdx === -1 || tileIdx === -1) return;
    const br = Math.floor(blankIdx / 3);
    const bc = blankIdx % 3;
    const tr = Math.floor(tileIdx / 3);
    const tc = tileIdx % 3;
    if (Math.abs(br - tr) + Math.abs(bc - tc) !== 1) return;
    const next = [...playBoard];
    next[blankIdx] = tile;
    next[tileIdx] = 0;
    setPlayBoard(next);
    setPlayMoves((m) => m + 1);
  };

  const handleGenerate = async (diff: "easy" | "medium" | "hard" | "worst31" | "unsolvable") => {
    setVisionError(null);
    try {
      const res = await generateBoard(diff);
      setPlayBoard(res.board);
      setPlayMoves(0);
      if (tab === "vision") {
        await runSolve(res.board);
      }
    } catch (err) {
      setVisionError(err instanceof Error ? err.message : "Failed to generate puzzle.");
    }
  };

  const handleChatSend = async (overridePrompt?: string) => {
    const prompt = (overridePrompt ?? chatInput).trim();
    if (!prompt || chatting) return;
    setChatInput("");
    const nextHist: ChatMessage[] = [...messages, { role: "user", content: prompt }];
    setMessages(nextHist);
    setChatting(true);
    try {
      const resp = await sendChatMessage(prompt, playBoard, messages, targetGoal);
      setMessages([
        ...nextHist,
        {
          role: "assistant",
          content: resp.reply,
          tool_calls: resp.tool_calls,
          mode: resp.mode,
          latency_ms: resp.latency_ms,
          total_tokens: resp.total_tokens,
        },
      ]);
    } catch (err) {
      setMessages([
        ...nextHist,
        {
          role: "assistant",
          content: `Request error: ${err instanceof Error ? err.message : "unknown"}`,
        },
      ]);
    } finally {
      setChatting(false);
    }
  };

  const activeStepObj = solveResult?.steps[stepIdx] ?? null;
  const displayBoard = activeStepObj?.board ?? extraction?.final_board ?? playBoard;
  const playInv = countInversions(playBoard);
  const goalInv = countInversions(targetGoal);
  const playSolvable = playInv % 2 === goalInv % 2;
  const playSolved = targetGoal.every((v, i) => playBoard[i] === v);
  const switchGoalAndSolve = (nextPreset: GoalPreset, boardToSolve: number[]) => {
    setGoalPreset(nextPreset);
    void runSolve(boardToSolve, solveAlgo, solveHeuristic, GOAL_PRESETS[nextPreset]);
  };

  return (
    <div className="mx-auto max-w-[1320px] px-5 py-7 md:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-4 border-b border-[#2c2722] pb-5 md:flex-row md:items-center md:justify-between">
        <div>
          <div className="flex items-center gap-3.5">
            <div className="font-display flex h-11 w-11 items-center justify-center rounded-md border border-[#c9a45c]/50 bg-[#141219] text-xl font-bold text-[#c9a45c] shadow-[inset_0_0_0_3px_#0c0b0f]">
              8P
            </div>
            <div>
              <h1 className="font-display text-[1.75rem] font-bold leading-tight tracking-wide text-[#f4efe6]">
                Multi-modal AI 8-Puzzle Solver
              </h1>
              <p className="mt-0.5 text-xs text-[#9e9587]">
                Neural digit classification, OpenCV rectification, optimal A*/IDA*, and Gemini reasoning
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`badge ${
              health?.classifier.ready
                ? "border-[#5a9c7d]/45 bg-[#5a9c7d]/10 text-[#9ad2b7]"
                : "border-[#c9a45c]/45 bg-[#c9a45c]/10 text-[#e3c88b]"
            }`}
          >
            <Activity className="h-3 w-3" />
            {health?.classifier.ready
              ? `${health.classifier.model_name} · ${health.classifier.backend}`
              : "Weights Pending (Colab)"}
          </span>
          <span
            className={`badge ${
              health?.gemini.enabled
                ? "border-[#c9a45c]/45 bg-[#c9a45c]/10 text-[#e3c88b]"
                : "border-[#322c26] bg-[#1a1720] text-[#b4ab9d]"
            }`}
          >
            <Sparkles className="h-3 w-3" />
            {health?.gemini.enabled ? `Gemini Live · ${health.gemini.model}` : "Gemini Offline Fallback"}
          </span>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="mb-6 flex flex-wrap gap-6 border-b border-[#24201c]">
        {(
          [
            ["vision", "Solve from Image", ImageIcon],
            ["tutor", "Play & Gemini Tutor", Gamepad2],
            ["puzzle15", "15-Puzzle (4×4)", Grid3x3],
            ["benchmarks", "Benchmarks & Ablations", BarChart3],
            ["system", "System & Colab Guide", Cpu],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`-mb-px inline-flex items-center gap-2 border-b-2 px-1 pb-3 text-sm font-medium transition ${
              tab === id
                ? "border-[#c9a45c] text-[#f4efe6]"
                : "border-transparent text-[#9e9587] hover:text-[#e3c88b]"
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </nav>

      {/* TAB 1: SOLVE FROM IMAGE */}
      {tab === "vision" && (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Left column: Upload & Controls */}
          <div className="space-y-4 lg:col-span-4">
            <section className="panel p-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">1. Input Puzzle Image</h2>
                <button
                  type="button"
                  onClick={() => (webcamActive ? stopWebcam() : void startWebcam())}
                  className="btn-secondary !px-2.5 !py-1 text-xs"
                >
                  <Camera className="h-3.5 w-3.5" />
                  {webcamActive ? "Stop Cam" : "Webcam"}
                </button>
              </div>

              {webcamActive ? (
                <div className="space-y-2">
                  <video ref={videoRef} autoPlay playsInline className="w-full rounded-md border border-[#322c26]" />
                  <button type="button" onClick={captureWebcam} className="btn-primary w-full">
                    Capture & Analyze Board
                  </button>
                </div>
              ) : (
                <label
                  className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-[#322c26] bg-[#0d0c11] px-4 py-6 text-center transition hover:border-[#c9a45c]/65 hover:bg-[#19161e]"
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const f = e.dataTransfer.files?.[0];
                    if (f) handleFileSelected(f);
                  }}
                >
                  <Upload className="mb-2 h-6 w-6 text-[#c9a45c]" />
                  <span className="text-sm font-medium text-[#e9e1d4]">
                    Drop photo / screenshot or click to upload
                  </span>
                  <span className="mt-1 text-xs text-[#7d7468]">PNG, JPG, WEBP · any theme or skew</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleFileSelected(f);
                    }}
                  />
                </label>
              )}

              {/* Sample Gallery */}
              {samples.length > 0 && (
                <div className="mt-4">
                  <p className="mb-2 text-xs font-medium text-[#9e9587]">
                    Try Sample Boards
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {samples.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => void handleSampleClick(s)}
                        className="rounded-lg border border-[#322c26] bg-[#1a1720] px-2.5 py-1 text-xs text-[#e9e1d4] transition hover:border-[#c9a45c]/70 hover:text-[#e3c88b]"
                      >
                        {s.title}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Decoder options */}
              <div className="mt-4 space-y-3 border-t border-[#2c2722] pt-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#9e9587]">Board Decoder</span>
                  <select
                    value={decoderMode}
                    onChange={(e) => setDecoderMode(e.target.value as "hybrid" | "hungarian" | "naive")}
                    className="rounded-lg border border-[#322c26] bg-[#0c0b0f] px-2 py-1 text-xs text-[#f4efe6]"
                  >
                    <option value="hybrid">Hybrid (CNN + Hungarian + Gemini)</option>
                    <option value="hungarian">Hungarian Constraint Repair</option>
                    <option value="naive">Naive Argmax (Baseline)</option>
                  </select>
                </div>

                <div>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-[#9e9587]">Confidence Gate τ</span>
                    <span className="tabular-nums text-[#e3c88b]">{confThreshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={0.99}
                    step={0.01}
                    value={confThreshold}
                    onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                    className="w-full accent-[#c9a45c]"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <label className="flex cursor-pointer items-center gap-2 text-[#cbc2b4]">
                    <input
                      type="checkbox"
                      checked={useGemini}
                      onChange={(e) => setUseGemini(e.target.checked)}
                      className="accent-[#c9a45c]"
                    />
                    Gemini Vision fallback
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-[#cbc2b4]">
                    <input
                      type="checkbox"
                      checked={autoOrient}
                      onChange={(e) => setAutoOrient(e.target.checked)}
                      className="accent-[#6db594]"
                    />
                    Auto-orient
                  </label>
                  <button
                    type="button"
                    disabled={!selectedBlob || extracting}
                    onClick={() => selectedBlob && void runExtraction(selectedBlob, manualCorners)}
                    className="btn-secondary !px-2.5 !py-1 text-xs"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${extracting ? "animate-spin" : ""}`} />
                    Re-run
                  </button>
                </div>

                {sourceBlob && (
                  <div className="flex items-center justify-between gap-1.5 border-t border-[#26221d] pt-2.5 text-xs">
                    <span className="text-[#9e9587]">
                      Orientation <span className="tabular-nums text-[#7d7468]">({rotationDeg}°)</span>
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={extracting}
                        onClick={() => void handleRotate(-90)}
                        className="btn-secondary !px-2 !py-1 text-xs"
                        title="Rotate 90° left"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        -90°
                      </button>
                      <button
                        type="button"
                        disabled={extracting}
                        onClick={() => void handleRotate(90)}
                        className="btn-secondary !px-2 !py-1 text-xs"
                        title="Rotate 90° right"
                      >
                        <RotateCw className="h-3.5 w-3.5" />
                        +90°
                      </button>
                      <button
                        type="button"
                        disabled={extracting}
                        onClick={() => void handleRotate(180)}
                        className="btn-secondary !px-2 !py-1 text-xs"
                        title="Flip 180°"
                      >
                        180°
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {visionError && (
                <div className="mt-3 rounded-md border border-[#b88642]/45 bg-[#b88642]/12 p-2.5 text-xs text-[#ebd0a2]">
                  {visionError}
                </div>
              )}
            </section>

            {/* Detected Board Corner Editor */}
            {previewUrl && extraction && (
              <section className="panel p-4">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#9e9587]">
                    Board Localization ({extraction.detection_strategy})
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="tabular-nums text-[10px] text-[#7d7468]">{rotationDeg}°</span>
                    <button
                      type="button"
                      disabled={!sourceBlob || extracting}
                      onClick={() => void handleRotate(-90)}
                      title="Rotate 90° counter-clockwise"
                      className="rounded-md border border-[#322c26] bg-[#1b1821] p-1 text-[#e9e1d4] transition hover:border-[#c9a45c]/70 hover:text-[#e3c88b] disabled:opacity-40"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      disabled={!sourceBlob || extracting}
                      onClick={() => void handleRotate(90)}
                      title="Rotate 90° clockwise"
                      className="rounded-md border border-[#322c26] bg-[#1b1821] p-1 text-[#e9e1d4] transition hover:border-[#c9a45c]/70 hover:text-[#e3c88b] disabled:opacity-40"
                    >
                      <RotateCw className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditCorners((e) => !e)}
                      className="text-xs font-medium text-[#c9a45c] hover:underline"
                    >
                      {editCorners ? "Done Adjusting" : "Adjust Corners"}
                    </button>
                  </div>
                </div>
                {editCorners && manualCorners ? (
                  <div className="space-y-2">
                    <CornerEditor
                      imageUrl={previewUrl}
                      corners={manualCorners}
                      imageWidth={extraction.image_width}
                      imageHeight={extraction.image_height}
                      onChange={setManualCorners}
                    />
                    <button
                      type="button"
                      disabled={!selectedBlob || extracting}
                      onClick={() => selectedBlob && void runExtraction(selectedBlob, manualCorners)}
                      className="btn-primary w-full text-xs"
                    >
                      Apply Corner Override & Re-Extract
                    </button>
                  </div>
                ) : (
                  <img
                    src={`data:image/png;base64,${extraction.warped_board_b64}`}
                    alt="Perspective rectified board"
                    className="mx-auto w-52 rounded-md border border-[#322c26]"
                  />
                )}
              </section>
            )}
          </div>

          {/* Middle column: Pipeline X-Ray */}
          <div className="space-y-4 lg:col-span-4">
            <section className="panel p-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">2. Pipeline X-Ray</h2>
                <button
                  type="button"
                  onClick={() => setShowGradcam((g) => !g)}
                  className={`badge cursor-pointer transition ${
                    showGradcam
                      ? "border-[#d49660]/60 bg-[#c4834c]/18 text-[#f0c7a3]"
                      : "border-[#322c26] bg-[#1b1821] text-[#cbc2b4]"
                  }`}
                >
                  <Flame className="h-3 w-3" />
                  Grad-CAM
                </button>
              </div>

              {!extraction ? (
                <div className="flex h-64 flex-col items-center justify-center rounded-md border border-[#2c2722] bg-[#0c0b0f] px-4 text-center text-xs text-[#9e9587]">
                  <Eye className="mb-2 h-6 w-6 text-[#5f584e]" />
                  Upload an image or click a sample board to inspect warped tiles, top-3 probabilities,
                  Grad-CAM heatmaps, parity validation, and Gemini escalation.
                </div>
              ) : (
                <>
                  {/* Status pills */}
                  <div className="mb-3 flex flex-wrap gap-1.5 text-[11px]">
                    <span
                      className={`badge ${
                        extraction.is_valid_permutation
                          ? "border-[#5a9c7d]/45 bg-[#5a9c7d]/10 text-[#8cc8aa]"
                          : "border-[#be5d5d]/45 bg-[#be5d5d]/12 text-[#e59b9b]"
                      }`}
                    >
                      {extraction.is_valid_permutation ? "Valid 0..8 Perm" : "Duplicate/Missing"}
                    </span>
                    <span
                      className={`badge ${
                        extraction.is_solvable
                          ? "border-[#c9a45c]/45 bg-[#c9a45c]/10 text-[#e3c88b]"
                          : "border-[#b88642]/45 bg-[#b88642]/12 text-[#ddb878]"
                      }`}
                    >
                      {extraction.is_solvable
                        ? `Solvable (inv=${extraction.inversion_count})`
                        : `Unsolvable (inv=${extraction.inversion_count})`}
                    </span>
                    <span className="badge border-[#322c26] bg-[#1b1821] tabular-nums text-[#cbc2b4]">
                      min p={extraction.min_confidence.toFixed(2)} · {extraction.latency_ms.toFixed(0)}ms
                    </span>
                    {extraction.auto_rotated_deg ? (
                      <span className="badge border-[#c9a45c]/55 bg-[#c9a45c]/14 text-[#e3c88b]">
                        Auto-rotated +{extraction.auto_rotated_deg}° (ONNX)
                      </span>
                    ) : null}
                    {extraction.escalated_to_gemini && (
                      <span className="badge border-[#b08cbc]/45 bg-[#9c78a8]/14 text-[#dfc7e8]">
                        <Sparkles className="h-3 w-3" />
                        Gemini Verified ({extraction.gemini_tokens} tok)
                      </span>
                    )}
                  </div>

                  {/* 3x3 Tile diagnostics */}
                  <div className="grid grid-cols-3 gap-2">
                    {extraction.tiles.map((t) => {
                      const imgSrc =
                        showGradcam && t.gradcam_b64
                          ? `data:image/png;base64,${t.gradcam_b64}`
                          : `data:image/png;base64,${t.preview_b64}`;
                      return (
                        <div
                          key={t.index}
                          className={`rounded-md border p-1.5 text-[10px] ${
                            t.verified_by_gemini
                              ? "border-[#b08cbc]/55 bg-[#1f1722]"
                              : t.flagged
                              ? "border-[#c9964e]/60 bg-[#22190e]"
                              : "border-[#2c2722] bg-[#0c0b0f]"
                          }`}
                        >
                          <div className="relative mb-1 overflow-hidden rounded-lg">
                            <img src={imgSrc} alt={`Cell ${t.index}`} className="aspect-square w-full object-cover" />
                            <span className="absolute right-1 top-1 rounded bg-[#0a090d]/92 px-1.5 py-0.5 tabular-nums text-[11px] font-bold text-[#f4efe6]">
                              {t.predicted === 0 ? "∅" : t.predicted}
                            </span>
                          </div>
                          <div className="space-y-0.5">
                            {t.top3.slice(0, 2).map((cand) => (
                              <div key={cand.digit} className="flex items-center gap-1">
                                <span className="w-3 tabular-nums text-[#9e9587]">
                                  {cand.digit === 0 ? "∅" : cand.digit}
                                </span>
                                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#1d1a23]">
                                  <div
                                    className={`h-full ${
                                      cand.digit === t.predicted ? "bg-[#c9a45c]" : "bg-[#4a423a]"
                                    }`}
                                    style={{ width: `${Math.round(cand.prob * 100)}%` }}
                                  />
                                </div>
                                <span className="w-7 text-right tabular-nums text-[#cbc2b4]">
                                  {Math.round(cand.prob * 100)}%
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {extraction.escalation_reason && (
                    <div className="mt-3 rounded-md border border-[#2c2722] bg-[#0c0b0f] p-2.5 text-[11px] text-[#cbc2b4]">
                      <span className="font-semibold text-[#ddb878]">Gate trigger: </span>
                      {extraction.escalation_reason}
                      {extraction.gemini_notes && (
                        <p className="mt-1 text-[#dfc7e8]">Gemini: {extraction.gemini_notes}</p>
                      )}
                    </div>
                  )}
                </>
              )}
            </section>

            {/* Quick Solver Picker */}
            <section className="panel p-4">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold text-[#9e9587]">
                  Search Configuration
                </h3>
                <button
                  type="button"
                  onClick={() => void handleGenerate("worst31")}
                  className="text-xs font-medium text-[#6db594] hover:underline"
                >
                  Load 31-move worst case
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={solveAlgo}
                  onChange={(e) => setSolveAlgo(e.target.value as "astar" | "idastar" | "bfs")}
                  className="rounded-lg border border-[#322c26] bg-[#0c0b0f] px-2.5 py-1.5 text-xs text-[#f4efe6]"
                >
                  <option value="astar">A* Search</option>
                  <option value="idastar">IDA* (O(d) memory)</option>
                  <option value="bfs">BFS Baseline</option>
                </select>
                <select
                  value={solveHeuristic}
                  onChange={(e) =>
                    setSolveHeuristic(e.target.value as "manhattan_linear" | "manhattan" | "misplaced")
                  }
                  disabled={solveAlgo === "bfs"}
                  className="rounded-lg border border-[#322c26] bg-[#0c0b0f] px-2.5 py-1.5 text-xs text-[#f4efe6] disabled:opacity-45"
                >
                  <option value="manhattan_linear">Manhattan + Linear Conflict</option>
                  <option value="manhattan">Manhattan Distance</option>
                  <option value="misplaced">Misplaced Tiles</option>
                </select>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-1.5 text-[11px]">
                {(["standard", "spiral"] as const).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => switchGoalAndSolve(preset, extraction?.final_board ?? playBoard)}
                    className={`rounded-lg border px-2 py-1.5 font-medium transition ${
                      goalPreset === preset
                        ? "border-[#c9a45c]/70 bg-[#c9a45c]/14 text-[#e3c88b]"
                        : "border-[#322c26] bg-[#0c0b0f] text-[#9e9587] hover:text-[#e9e1d4]"
                    }`}
                  >
                    {preset === "standard" ? "Goal: 123/456/78∅" : "Goal: 123/8∅4/765"}
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={solving}
                onClick={() => void runSolve(extraction?.final_board ?? playBoard)}
                className="btn-primary mt-2.5 w-full text-xs"
              >
                {solving ? "Searching..." : "Solve Optimally"}
              </button>
            </section>
          </div>

          {/* Right column: Solution Visualizer */}
          <div className="space-y-4 lg:col-span-4">
            <section className="panel p-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">3. Solution Visualizer</h2>
                <label className="flex cursor-pointer items-center gap-1.5 text-xs text-[#9e9587]">
                  <input
                    type="checkbox"
                    checked={showDistances}
                    onChange={(e) => setShowDistances(e.target.checked)}
                    className="accent-[#c9a45c]"
                  />
                  Show d(tile)
                </label>
              </div>

              <div className="flex flex-col items-center">
                <PuzzleBoard
                  board={displayBoard}
                  goalBoard={targetGoal}
                  size={272}
                  movedTile={activeStepObj?.moved_tile ?? null}
                  showDistances={showDistances}
                />

                {solveResult && !solveResult.solvable && (
                  <div className="mt-3 w-full space-y-2 rounded-md border border-[#b88642]/45 bg-[#b88642]/12 p-3 text-xs text-[#ebd0a2]">
                    <div className="flex items-start gap-2">
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                      <span>{solveResult.error}</span>
                    </div>
                    {solveResult.alt_goal_solvable &&
                      ((goalPreset === "standard" && solveResult.alt_goal_solvable.spiral) ||
                        (goalPreset === "spiral" && solveResult.alt_goal_solvable.standard)) && (
                        <button
                          type="button"
                          onClick={() =>
                            switchGoalAndSolve(
                              goalPreset === "standard" ? "spiral" : "standard",
                              solveResult.start_board
                            )
                          }
                          className="btn-primary w-full !py-1.5 text-xs"
                        >
                          Switch to {goalPreset === "standard" ? "Spiral Goal (123/8∅4/765)" : "Standard Goal (123/456/78∅)"} & Solve
                        </button>
                      )}
                  </div>
                )}

                {solveResult && solveResult.solved && (
                  <div className="mt-3 w-full space-y-3">
                    <div className="flex items-center justify-between rounded-md border border-[#2c2722] bg-[#0c0b0f] px-3 py-2 text-xs">
                      <span className="font-medium text-[#e9e1d4]">{activeStepObj?.description}</span>
                      <span className="tabular-nums text-[#e3c88b]">
                        {stepIdx}/{solveResult.solution_length}
                      </span>
                    </div>

                    {/* Playback bar */}
                    <div className="flex items-center justify-center gap-1.5">
                      <button
                        type="button"
                        className="btn-secondary !p-2"
                        onClick={() => {
                          setPlaying(false);
                          setStepIdx(0);
                        }}
                        title="Reset"
                      >
                        <RotateCcw className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        className="btn-secondary !p-2"
                        onClick={() => {
                          setPlaying(false);
                          setStepIdx((p) => Math.max(0, p - 1));
                        }}
                        title="Previous (←)"
                      >
                        <ChevronLeft className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        className="btn-primary !px-5"
                        onClick={() => {
                          if (stepIdx >= solveResult.solution_length) setStepIdx(0);
                          setPlaying((p) => !p);
                        }}
                      >
                        {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                        {playing ? "Pause" : "Play"}
                      </button>
                      <button
                        type="button"
                        className="btn-secondary !p-2"
                        onClick={() => {
                          setPlaying(false);
                          setStepIdx((p) => Math.min(solveResult.solution_length, p + 1));
                        }}
                        title="Next (→)"
                      >
                        <ChevronRight className="h-4 w-4" />
                      </button>
                    </div>

                    <div className="flex items-center justify-between gap-3 text-[11px] text-[#9e9587]">
                      <span>Speed</span>
                      <input
                        type="range"
                        min={160}
                        max={1100}
                        step={40}
                        value={1260 - speedMs}
                        onChange={(e) => setSpeedMs(1260 - parseInt(e.target.value, 10))}
                        className="flex-1 accent-[#6db594]"
                      />
                      <span className="tabular-nums">{speedMs}ms</span>
                    </div>

                    {/* Key Telemetry */}
                    <div className="grid grid-cols-3 gap-2 text-center tabular-nums text-xs">
                      <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2">
                        <div className="text-[10px] text-[#9e9587]">Expanded</div>
                        <div className="font-bold text-[#f4efe6]">
                          {solveResult.nodes_expanded.toLocaleString()}
                        </div>
                      </div>
                      <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2">
                        <div className="text-[10px] text-[#9e9587]">Runtime</div>
                        <div className="font-bold text-[#8cc8aa]">
                          {solveResult.runtime_ms.toFixed(2)} ms
                        </div>
                      </div>
                      <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2">
                        <div className="text-[10px] text-[#9e9587]">Branch b*</div>
                        <div className="font-bold text-[#e3c88b]">
                          {solveResult.effective_branching_factor.toFixed(2)}
                        </div>
                      </div>
                    </div>

                    <TelemetryChart
                      steps={solveResult.steps}
                      activeStep={stepIdx}
                      onSelectStep={(i) => {
                        setPlaying(false);
                        setStepIdx(i);
                      }}
                    />

                    {/* Explain & Export */}
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        disabled={stepIdx === 0 || explaining}
                        onClick={() => void handleExplainCurrentStep()}
                        className="btn-secondary flex-1 text-xs"
                      >
                        <Sparkles className="h-3.5 w-3.5 text-[#c9a45c]" />
                        {explaining ? "Explaining..." : "Explain Move"}
                      </button>
                      <button
                        type="button"
                        disabled={exportingGif}
                        onClick={() => void handleExportGif()}
                        className="btn-secondary text-xs"
                      >
                        <Download className="h-3.5 w-3.5" />
                        GIF
                      </button>
                      <button type="button" onClick={handleExportJson} className="btn-secondary text-xs">
                        JSON
                      </button>
                    </div>

                    {stepNote && (
                      <div className="rounded-md border border-[#c9a45c]/40 bg-[#1c1710] p-3 text-xs">
                        <div className="mb-1 flex items-center justify-between font-semibold text-[#e3c88b]">
                          <span>{stepNote.headline}</span>
                          <span className="tabular-nums text-[10px] text-[#9e9587]">{stepNote.source}</span>
                        </div>
                        <p className="leading-relaxed text-[#e9e1d4]">{stepNote.explanation}</p>
                        <p className="mt-1 text-[11px] text-[#8cc8aa]">Goal: {stepNote.strategic_goal}</p>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>

            {/* Algorithm Comparison */}
            {solveResult?.comparison && solveResult.comparison.length > 0 && (
              <section className="panel p-4">
                <h3 className="mb-2 text-xs font-semibold text-[#9e9587]">
                  Algorithm Comparison (Same Board)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left tabular-nums text-[11px]">
                    <thead className="border-b border-[#2c2722] text-[#9e9587]">
                      <tr>
                        <th className="py-1.5 pr-2">Algorithm</th>
                        <th className="py-1.5 text-right">Expanded</th>
                        <th className="py-1.5 text-right">ms</th>
                        <th className="py-1.5 pl-2 text-right">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#24201b]">
                      {solveResult.comparison.map((row) => (
                        <tr key={row.label}>
                          <td className="py-1.5 pr-2 text-[#e9e1d4]">{row.label}</td>
                          <td className="py-1.5 text-right text-[#e3c88b]">
                            {row.nodes_expanded.toLocaleString()}
                          </td>
                          <td className="py-1.5 text-right text-[#cbc2b4]">{row.runtime_ms.toFixed(2)}</td>
                          <td
                            className={`py-1.5 pl-2 text-right ${
                              row.solved ? "text-[#6db594]" : "text-[#d4a960]"
                            }`}
                          >
                            {row.solved ? `${row.solution_length} mv` : "limit"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: PLAY & GEMINI TUTOR */}
      {tab === "tutor" && (
        <div className="grid gap-5 lg:grid-cols-12">
          <section className="panel flex flex-col items-center p-6 lg:col-span-5">
            <h2 className="mb-1 font-display text-[1.38rem] font-semibold tracking-wide text-[#f4efe6]">Interactive 8-Puzzle</h2>
            <p className="mb-4 text-xs text-[#9e9587]">Click any tile adjacent to the blank space to slide it.</p>

            <PuzzleBoard
              board={playBoard}
              goalBoard={targetGoal}
              size={308}
              interactive
              showDistances={showDistances}
              onTileClick={handlePlayTileClick}
            />

            <div className="mt-3 flex gap-1.5 text-[11px]">
              {(["standard", "spiral"] as const).map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => setGoalPreset(preset)}
                  className={`rounded-lg border px-2.5 py-1 font-medium transition ${
                    goalPreset === preset
                      ? "border-[#c9a45c]/70 bg-[#c9a45c]/14 text-[#e3c88b]"
                      : "border-[#322c26] bg-[#0c0b0f] text-[#9e9587] hover:text-[#e9e1d4]"
                  }`}
                >
                  {preset === "standard" ? "Standard Goal" : "Spiral Goal"}
                </button>
              ))}
            </div>

            <div className="mt-4 flex flex-wrap justify-center gap-2 text-xs">
              <span className="badge border-[#322c26] bg-[#1d1a23] tabular-nums text-[#e9e1d4]">
                Moves: {playMoves}
              </span>
              <span
                className={`badge tabular-nums ${
                  playSolvable
                    ? "border-[#5a9c7d]/45 bg-[#5a9c7d]/10 text-[#8cc8aa]"
                    : "border-[#b88642]/45 bg-[#b88642]/12 text-[#ddb878]"
                }`}
              >
                Inversions: {playInv} ({playInv % 2 === 0 ? "even" : "odd"} ·{" "}
                {playSolvable ? "solvable" : "unsolvable"})
              </span>
              {playSolved && (
                <span className="badge border-[#5a9c7d]/60 bg-[#5a9c7d]/18 text-[#a9dec3]">
                  <CheckCircle2 className="h-3 w-3" /> Solved!
                </span>
              )}
            </div>

            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {(["easy", "medium", "hard", "worst31", "unsolvable"] as const).map((diff) => (
                <button
                  key={diff}
                  type="button"
                  onClick={() => void handleGenerate(diff)}
                  className="btn-secondary !px-3 !py-1.5 text-xs capitalize"
                >
                  {diff === "worst31" ? "31-Move Hardest" : diff}
                </button>
              ))}
            </div>
            <label className="mt-3 flex cursor-pointer items-center gap-2 text-xs text-[#9e9587]">
              <input
                type="checkbox"
                checked={showDistances}
                onChange={(e) => setShowDistances(e.target.checked)}
                className="accent-[#c9a45c]"
              />
              Show per-tile Manhattan displacement
            </label>
          </section>

          <section className="panel flex h-[540px] flex-col p-4 lg:col-span-7">
            <div className="mb-3 flex items-center justify-between border-b border-[#2c2722] pb-2.5">
              <div className="flex items-center gap-2">
                <Bot className="h-5 w-5 text-[#c9a45c]" />
                <div>
                  <h2 className="font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">Gemini Function-Calling Tutor</h2>
                  <p className="text-[11px] text-[#9e9587]">
                    Grounded in 7 deterministic Python tools — never invents illegal moves.
                  </p>
                </div>
              </div>
              <span className="badge border-[#322c26] bg-[#1d1a23] tabular-nums text-[10px] text-[#cbc2b4]">
                {health?.gemini.enabled ? "LIVE" : "OFFLINE FALLBACK"}
              </span>
            </div>

            <div className="flex-1 space-y-3 overflow-y-auto pr-1">
              {messages.map((msg, i) => (
                <div
                  key={i}
                  className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[85%] rounded-lg px-3.5 py-2.5 text-xs leading-relaxed ${
                      msg.role === "user"
                        ? "bg-[#c9a45c] text-[#120f0a] font-medium"
                        : "border border-[#2c2722] bg-[#0c0b0f] text-[#e9e1d4]"
                    }`}
                  >
                    {msg.tool_calls && msg.tool_calls.length > 0 && (
                      <div className="mb-2 flex flex-wrap gap-1">
                        {msg.tool_calls.map((tc, j) => (
                          <span
                            key={j}
                            className="inline-flex items-center gap-1 rounded-md border border-[#5a9c7d]/40 bg-[#5a9c7d]/10 px-1.5 py-0.5 tabular-nums text-[10px] text-[#8cc8aa]"
                          >
                            <Wrench className="h-2.5 w-2.5" />
                            {tc.name}
                          </span>
                        ))}
                      </div>
                    )}
                    <p className="whitespace-pre-wrap">{msg.content}</p>
                    {msg.mode && (
                      <div className="mt-1.5 tabular-nums text-[10px] text-[#7d7468]">
                        {msg.mode}
                        {msg.total_tokens ? ` · ${msg.total_tokens} tok` : ""}
                        {msg.latency_ms ? ` · ${msg.latency_ms.toFixed(0)}ms` : ""}
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-3 flex flex-wrap gap-1.5">
              {[
                "Give me a hint without spoiling the whole path",
                "Is this board solvable and why?",
                "Compare BFS, A*, and IDA* on this board",
                "How many optimal moves remain?",
              ].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void handleChatSend(q)}
                  className="rounded-lg border border-[#322c26] bg-[#1a1720] px-2.5 py-1 text-[11px] text-[#cbc2b4] transition hover:border-[#c9a45c]/65 hover:text-[#f4efe6]"
                >
                  {q}
                </button>
              ))}
            </div>

            <form
              className="mt-2.5 flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                void handleChatSend();
              }}
            >
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask about parity, heuristics, or optimal moves..."
                className="flex-1 rounded-md border border-[#322c26] bg-[#0c0b0f] px-3.5 py-2 text-sm text-[#f4efe6] placeholder:text-[#7d7468] focus:border-[#c9a45c] focus:outline-none"
              />
              <button type="submit" disabled={chatting || !chatInput.trim()} className="btn-primary">
                <Send className="h-4 w-4" />
                {chatting ? "..." : "Send"}
              </button>
            </form>
          </section>
        </div>
      )}

      {/* TAB 2.5: 15-PUZZLE (4x4) IDA* SOLVER */}
      {tab === "puzzle15" && (
        <div className="grid gap-5 lg:grid-cols-12">
          <section className="panel flex flex-col items-center p-6 lg:col-span-6">
            <h2 className="mb-1 font-display text-[1.38rem] font-semibold tracking-wide text-[#f4efe6]">15-Puzzle (4×4) — IDA* Mode</h2>
            <p className="mb-4 text-xs text-[#9e9587]">
              Even-width solvability theorem: (inversions + blank row from bottom) must be odd.
            </p>
            <PuzzleBoard15
              board={res15?.steps[step15]?.board ?? board15}
              size={324}
              movedTile={res15?.steps[step15]?.moved_tile ?? null}
              interactive={!playing15}
              onTileClick={(tile) => {
                const cur = res15?.steps[step15]?.board ?? board15;
                const bIdx = cur.indexOf(0);
                const tIdx = cur.indexOf(tile);
                if (
                  Math.abs(Math.floor(bIdx / 4) - Math.floor(tIdx / 4)) +
                    Math.abs((bIdx % 4) - (tIdx % 4)) !==
                  1
                )
                  return;
                const next = [...cur];
                next[bIdx] = tile;
                next[tIdx] = 0;
                setBoard15(next);
                setRes15(null);
                setStep15(0);
              }}
            />
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {(["easy", "medium", "hard"] as const).map((diff) => (
                <button
                  key={diff}
                  type="button"
                  onClick={() => {
                    setErr15(null);
                    setPlaying15(false);
                    void generateBoard15(diff)
                      .then((r) => {
                        setBoard15(r.board);
                        setRes15(null);
                        setStep15(0);
                      })
                      .catch((e) => setErr15(e instanceof Error ? e.message : "Failed to scramble."));
                  }}
                  className="btn-secondary !px-3 !py-1.5 text-xs capitalize"
                >
                  Scramble {diff}
                </button>
              ))}
              <button
                type="button"
                disabled={solving15}
                onClick={() => {
                  setErr15(null);
                  setPlaying15(false);
                  setSolving15(true);
                  void solveBoard15(board15)
                    .then((r) => {
                      setRes15(r);
                      setStep15(0);
                      if (!r.solved) setErr15(r.error);
                    })
                    .catch((e) => setErr15(e instanceof Error ? e.message : "Solve failed."))
                    .finally(() => setSolving15(false));
                }}
                className="btn-primary !px-4 !py-1.5 text-xs"
              >
                {solving15 ? "Running IDA*..." : "Solve with IDA*"}
              </button>
            </div>
            {err15 && (
              <div className="mt-3 rounded-md border border-[#b88642]/45 bg-[#b88642]/12 p-2.5 text-xs text-[#ebd0a2]">
                {err15}
              </div>
            )}
          </section>

          <section className="panel space-y-4 p-6 lg:col-span-6">
            <h3 className="font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">4×4 IDA* Optimal Trace</h3>
            {!res15 || !res15.solved ? (
              <p className="text-xs text-[#9e9587]">
                Scramble a 4×4 board or slide tiles manually, then click <strong>Solve with IDA*</strong>{" "}
                using Manhattan + Linear Conflict (memory-efficient O(d) iterative deepening search).
              </p>
            ) : (
              <>
                <div className="grid grid-cols-3 gap-2 text-center tabular-nums text-xs">
                  <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2.5">
                    <div className="text-[10px] text-[#9e9587]">Optimal Moves</div>
                    <div className="text-lg font-bold text-[#8cc8aa]">{res15.solution_length}</div>
                  </div>
                  <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2.5">
                    <div className="text-[10px] text-[#9e9587]">Nodes Expanded</div>
                    <div className="text-lg font-bold text-[#e3c88b]">
                      {res15.nodes_expanded.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#2c2722] bg-[#0c0b0f] p-2.5">
                    <div className="text-[10px] text-[#9e9587]">Runtime</div>
                    <div className="text-lg font-bold text-[#f4efe6]">{res15.runtime_ms.toFixed(1)} ms</div>
                  </div>
                </div>
                <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] px-3 py-2 text-xs text-[#e9e1d4]">
                  Step {step15}/{res15.solution_length}: {res15.steps[step15]?.description} ·{" "}
                  <span className="tabular-nums text-[#e3c88b]">
                    g={res15.steps[step15]?.g} h={res15.steps[step15]?.h} f={res15.steps[step15]?.f}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    className="btn-secondary !p-2"
                    onClick={() => {
                      setPlaying15(false);
                      setStep15(0);
                    }}
                  >
                    <RotateCcw className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    className="btn-secondary !p-2"
                    onClick={() => {
                      setPlaying15(false);
                      setStep15((p) => Math.max(0, p - 1));
                    }}
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    className="btn-primary flex-1"
                    onClick={() => {
                      if (step15 >= res15.solution_length) setStep15(0);
                      setPlaying15((p) => !p);
                    }}
                  >
                    {playing15 ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                    {playing15 ? "Pause" : "Play Solution"}
                  </button>
                  <button
                    type="button"
                    className="btn-secondary !p-2"
                    onClick={() => {
                      setPlaying15(false);
                      setStep15((p) => Math.min(res15.solution_length, p + 1));
                    }}
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
                <p className="tabular-nums text-[11px] text-[#9e9587]">
                  Parity check: inversions={res15.inversions} + blankRowFromBottom=
                  {res15.blank_row_from_bottom} = {res15.inversions + res15.blank_row_from_bottom} (odd ✓)
                </p>
              </>
            )}
          </section>
        </div>
      )}

      {/* TAB 3: BENCHMARKS & ABLATIONS */}
      {tab === "benchmarks" && (
        <div className="space-y-5">
          {!benchmarks?.available || !benchmarks.summary ? (
            <div className="panel p-8 text-center">
              <BarChart3 className="mx-auto mb-3 h-8 w-8 text-[#7d7468]" />
              <h2 className="font-display text-[1.38rem] font-semibold tracking-wide text-[#f4efe6]">No Benchmarks Generated Yet</h2>
              <p className="mx-auto mt-1 max-w-xl text-xs text-[#9e9587]">
                Run <code className="rounded bg-[#1d1a23] px-1.5 py-0.5 text-[#e3c88b]">notebooks/train_colab.ipynb</code>{" "}
                on Google Colab (T4 GPU) or execute{" "}
                <code className="rounded bg-[#1d1a23] px-1.5 py-0.5 text-[#e3c88b]">python scripts/run_benchmarks.py</code>{" "}
                locally to populate verified metrics, calibration diagrams, and ablation plots.
              </p>
            </div>
          ) : (
            <>
              {benchmarks.summary.calibration && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    Calibration & ONNX Deployment ({benchmarks.summary.calibration.model_name})
                  </h2>
                  <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-5">
                    <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] p-3">
                      <div className="text-[#9e9587]">Temperature (T)</div>
                      <div className="mt-1 tabular-nums text-base font-bold text-[#e3c88b]">
                        {benchmarks.summary.calibration.temperature.toFixed(4)}
                      </div>
                    </div>
                    <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] p-3">
                      <div className="text-[#9e9587]">ECE (before → after)</div>
                      <div className="mt-1 tabular-nums text-sm font-bold text-[#8cc8aa]">
                        {benchmarks.summary.calibration.ece_before.toFixed(4)} →{" "}
                        {benchmarks.summary.calibration.ece_after.toFixed(4)}
                      </div>
                    </div>
                    <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] p-3">
                      <div className="text-[#9e9587]">ONNX Size</div>
                      <div className="mt-1 tabular-nums text-base font-bold text-[#f4efe6]">
                        {benchmarks.summary.calibration.onnx_size_mb} MB
                      </div>
                    </div>
                    <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] p-3">
                      <div className="text-[#9e9587]">9-Tile Latency (CPU)</div>
                      <div className="mt-1 tabular-nums text-sm font-bold text-[#e3c88b]">
                        {benchmarks.summary.calibration.onnx_latency_9tiles_ms} ms (PT:{" "}
                        {benchmarks.summary.calibration.pt_latency_9tiles_ms} ms)
                      </div>
                    </div>
                    <div className="rounded-md border border-[#2c2722] bg-[#0c0b0f] p-3">
                      <div className="text-[#9e9587]">ONNX Parity</div>
                      <div className="mt-1 tabular-nums text-sm font-bold text-[#8cc8aa]">
                        {benchmarks.summary.calibration.parity.passed ? "PASS" : "FAIL"} (Δ{" "}
                        {benchmarks.summary.calibration.parity.max_abs_diff})
                      </div>
                    </div>
                  </div>
                </section>
              )}

              {benchmarks.summary.decoders.real_photo_ood.length > 0 && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    Real-World Web OOD Boards (Unseen Public Diagrams)
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left tabular-nums text-xs">
                      <thead className="border-b border-[#2c2722] text-[#9e9587]">
                        <tr>
                          <th className="py-2 pr-3">Decoder</th>
                          <th className="py-2 text-right">Boards</th>
                          <th className="py-2 text-right">Tile Acc</th>
                          <th className="py-2 text-right">Exact Board</th>
                          <th className="py-2 text-right">Gemini Esc.</th>
                          <th className="py-2 text-right">Latency (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#24201b]">
                        {benchmarks.summary.decoders.real_photo_ood.map((d) => (
                          <tr key={d.decoder}>
                            <td className="py-2 pr-3 text-[#e3c88b]">{d.decoder}</td>
                            <td className="py-2 text-right">{d.boards}</td>
                            <td className="py-2 text-right">{(d.tile_accuracy * 100).toFixed(2)}%</td>
                            <td className="py-2 text-right text-[#8cc8aa]">
                              {(d.full_board_exact_match * 100).toFixed(2)}%
                            </td>
                            <td className="py-2 text-right">{(d.escalation_rate * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right">{d.avg_latency_ms}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {benchmarks.summary.models.length > 0 && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    1. Model & Custom-Dataset Ablation
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left tabular-nums text-xs">
                      <thead className="border-b border-[#2c2722] text-[#9e9587]">
                        <tr>
                          <th className="py-2 pr-3">Run</th>
                          <th className="py-2 pr-3">Params</th>
                          <th className="py-2 pr-3 text-right">Val F1</th>
                          <th className="py-2 pr-3 text-right">Test Acc</th>
                          <th className="py-2 pr-3 text-right">Test F1</th>
                          <th className="py-2 text-right">Time (s)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#24201b]">
                        {benchmarks.summary.models.map((m) => (
                          <tr key={m.run}>
                            <td className="py-2 pr-3 text-[#e3c88b]">{m.run}</td>
                            <td className="py-2 pr-3 text-[#cbc2b4]">{m.params.toLocaleString()}</td>
                            <td className="py-2 pr-3 text-right">{(m.val_macro_f1 * 100).toFixed(2)}%</td>
                            <td className="py-2 pr-3 text-right text-[#8cc8aa]">
                              {(m.test_accuracy * 100).toFixed(2)}%
                            </td>
                            <td className="py-2 pr-3 text-right">{(m.test_macro_f1 * 100).toFixed(2)}%</td>
                            <td className="py-2 text-right text-[#9e9587]">{m.train_time_s}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {benchmarks.summary.decoders.synthetic_ood.length > 0 && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    2. End-to-End Board Reconstruction (Synthetic OOD — Unseen Fonts)
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left tabular-nums text-xs">
                      <thead className="border-b border-[#2c2722] text-[#9e9587]">
                        <tr>
                          <th className="py-2 pr-3">Decoder</th>
                          <th className="py-2 text-right">Boards</th>
                          <th className="py-2 text-right">Tile Acc</th>
                          <th className="py-2 text-right">Exact Board</th>
                          <th className="py-2 text-right">Gemini Esc.</th>
                          <th className="py-2 text-right">Latency (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#24201b]">
                        {benchmarks.summary.decoders.synthetic_ood.map((d) => (
                          <tr key={d.decoder}>
                            <td className="py-2 pr-3 text-[#e3c88b]">{d.decoder}</td>
                            <td className="py-2 text-right">{d.boards}</td>
                            <td className="py-2 text-right">{(d.tile_accuracy * 100).toFixed(2)}%</td>
                            <td className="py-2 text-right text-[#8cc8aa]">
                              {(d.full_board_exact_match * 100).toFixed(2)}%
                            </td>
                            <td className="py-2 text-right">{(d.escalation_rate * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right">{d.avg_latency_ms}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {benchmarks.summary.pure_llm_vs_hybrid.length > 0 && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    3. Pure Gemini vs. Neuro-Symbolic Hybrid
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left tabular-nums text-xs">
                      <thead className="border-b border-[#2c2722] text-[#9e9587]">
                        <tr>
                          <th className="py-2 pr-3">Depth</th>
                          <th className="py-2 pr-3">Method</th>
                          <th className="py-2 text-right">Legal %</th>
                          <th className="py-2 text-right">Solve %</th>
                          <th className="py-2 text-right">Optimal %</th>
                          <th className="py-2 text-right">Latency (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#24201b]">
                        {benchmarks.summary.pure_llm_vs_hybrid.map((row, idx) => (
                          <tr key={idx}>
                            <td className="py-2 pr-3">{row.depth}</td>
                            <td className="py-2 pr-3 text-[#e3c88b]">{row.method}</td>
                            <td className="py-2 text-right">{(row.legal_rate * 100).toFixed(0)}%</td>
                            <td className="py-2 text-right text-[#8cc8aa]">
                              {(row.solve_rate * 100).toFixed(0)}%
                            </td>
                            <td className="py-2 text-right">{(row.optimal_rate * 100).toFixed(0)}%</td>
                            <td className="py-2 text-right">{row.avg_latency_ms}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {benchmarks.summary.solvers.some((s) => s.depth === 20) && (
                <section className="panel p-5">
                  <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">
                    4. Search Engine Efficiency (Depth 20)
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left tabular-nums text-xs">
                      <thead className="border-b border-[#2c2722] text-[#9e9587]">
                        <tr>
                          <th className="py-2 pr-3">Algorithm</th>
                          <th className="py-2 text-right">Solve Rate</th>
                          <th className="py-2 text-right">Avg Nodes Expanded</th>
                          <th className="py-2 text-right">Avg Runtime (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#24201b]">
                        {benchmarks.summary.solvers
                          .filter((s) => s.depth === 20)
                          .map((s) => (
                            <tr key={s.algorithm}>
                              <td className="py-2 pr-3 text-[#e3c88b]">{s.algorithm}</td>
                              <td className="py-2 text-right">{(s.solve_rate * 100).toFixed(0)}%</td>
                              <td className="py-2 text-right text-[#8cc8aa]">
                                {s.avg_nodes_expanded !== null
                                  ? s.avg_nodes_expanded.toLocaleString()
                                  : "limit"}
                              </td>
                              <td className="py-2 text-right">
                                {s.avg_runtime_ms !== null ? s.avg_runtime_ms.toFixed(3) : "limit"}
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {benchmarks.artifacts.length > 0 && (
                <div className="grid gap-4 md:grid-cols-2">
                  {benchmarks.artifacts.map((art) => (
                    <figure key={art.filename} className="panel overflow-hidden p-3">
                      <img src={art.url} alt={art.name} className="w-full rounded-lg" />
                      <figcaption className="mt-2 text-center text-xs font-medium text-[#cbc2b4]">
                        {art.name}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 4: SYSTEM & COLAB GUIDE */}
      {tab === "system" && (
        <div className="grid gap-5 md:grid-cols-2">
          <section className="panel p-5">
            <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">Runtime Telemetry</h2>
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between border-b border-[#26221d] pb-1.5">
                <dt className="text-[#9e9587]">Classifier Loaded</dt>
                <dd className="tabular-nums text-[#f4efe6]">{health?.classifier.ready ? "Yes" : "No"}</dd>
              </div>
              <div className="flex justify-between border-b border-[#26221d] pb-1.5">
                <dt className="text-[#9e9587]">Inference Backend</dt>
                <dd className="tabular-nums text-[#e3c88b]">{health?.classifier.backend ?? "—"}</dd>
              </div>
              <div className="flex justify-between border-b border-[#26221d] pb-1.5">
                <dt className="text-[#9e9587]">Architecture / Params</dt>
                <dd className="tabular-nums text-[#f4efe6]">
                  {health?.classifier.model_name} ({health?.classifier.num_params.toLocaleString() ?? 0})
                </dd>
              </div>
              <div className="flex justify-between border-b border-[#26221d] pb-1.5">
                <dt className="text-[#9e9587]">Calibration Temperature (T)</dt>
                <dd className="tabular-nums text-[#8cc8aa]">{health?.classifier.temperature ?? 1.0}</dd>
              </div>
              <div className="flex justify-between border-b border-[#26221d] pb-1.5">
                <dt className="text-[#9e9587]">ECE (before → after)</dt>
                <dd className="tabular-nums text-[#e9e1d4]">
                  {health?.classifier.ece_before ?? "—"} → {health?.classifier.ece_after ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#9e9587]">Gemini Integration</dt>
                <dd className="tabular-nums text-[#e3c88b]">
                  {health?.gemini.mode} ({health?.gemini.model})
                </dd>
              </div>
            </dl>
            <button type="button" onClick={() => void loadMeta()} className="btn-secondary mt-4 text-xs">
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh Status
            </button>
          </section>

          <section className="panel p-5">
            <h2 className="mb-3 font-display text-[1.18rem] font-semibold tracking-wide text-[#f4efe6]">Google Colab T4 Training Workflow</h2>
            <ol className="list-decimal space-y-2 pl-4 text-xs leading-relaxed text-[#cbc2b4]">
              <li>
                Open <code className="rounded bg-[#1d1a23] px-1 py-0.5 text-[#e3c88b]">notebooks/train_colab.ipynb</code>{" "}
                in Google Colab and switch runtime to <strong>T4 GPU</strong>.
              </li>
              <li>
                Upload a zip of this repo (or point <code className="rounded bg-[#1d1a23] px-1 py-0.5">REPO_URL</code> to GitHub).
              </li>
              <li>
                Run all cells to build the custom multi-domain MNIST dataset, train MLP/PuzzleCNN/CompactResNet +
                vanilla-MNIST ablation, calibrate temperature, export ONNX, and generate benchmarks.
              </li>
              <li>
                Extract downloaded <code className="rounded bg-[#1d1a23] px-1 py-0.5 text-[#8cc8aa]">multimodal_ai_8_puzzle_solver_colab_artifacts.zip</code>{" "}
                into the project root so <code className="rounded bg-[#1d1a23] px-1 py-0.5">models/</code> and{" "}
                <code className="rounded bg-[#1d1a23] px-1 py-0.5">docs/benchmarks/</code> populate automatically.
              </li>
              <li>
                Put your Google AI Studio key inside a local gitignored{" "}
                <code className="rounded bg-[#1d1a23] px-1 py-0.5">.env</code> file as{" "}
                <code className="rounded bg-[#1d1a23] px-1 py-0.5">GEMINI_API_KEY=...</code>.
              </li>
            </ol>
          </section>
        </div>
      )}
    </div>
  );
}
