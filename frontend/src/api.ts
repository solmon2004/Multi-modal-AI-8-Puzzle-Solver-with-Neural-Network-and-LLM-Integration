import type {
  BenchmarksPayload,
  ChatMessage,
  ExtractionResult,
  HealthStatus,
  MoveExplanation,
  SampleItem,
  Solve15Result,
  SolveResult,
  SolveStep,
} from "./types";

async function ensureOk<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthStatus> {
  return ensureOk<HealthStatus>(await fetch("/api/health"));
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const data = await ensureOk<{ samples: SampleItem[] }>(await fetch("/api/samples"));
  return data.samples;
}

export async function extractBoardImage(
  file: Blob,
  opts: {
    decoderMode: string;
    useGemini: boolean;
    includeGradcam: boolean;
    confidenceThreshold: number;
    corners?: number[][] | null;
    goal?: number[];
    autoOrient?: boolean;
  }
): Promise<ExtractionResult> {
  const form = new FormData();
  form.append("file", file, "board.png");
  form.append("decoder_mode", opts.decoderMode);
  form.append("use_gemini", String(opts.useGemini));
  form.append("include_gradcam", String(opts.includeGradcam));
  form.append("confidence_threshold", String(opts.confidenceThreshold));
  form.append("auto_orient", String(opts.autoOrient ?? true));
  if (opts.corners && opts.corners.length === 4) {
    form.append("corners_json", JSON.stringify(opts.corners));
  }
  if (opts.goal && opts.goal.length === 9) {
    form.append("goal_json", JSON.stringify(opts.goal));
  }
  return ensureOk<ExtractionResult>(
    await fetch("/api/extract", { method: "POST", body: form })
  );
}

export async function solveBoard(
  board: number[],
  algorithm: "bfs" | "astar" | "idastar" = "astar",
  heuristic: "misplaced" | "manhattan" | "manhattan_linear" = "manhattan_linear",
  compareAll = true,
  goal?: number[]
): Promise<SolveResult> {
  return ensureOk<SolveResult>(
    await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ board, algorithm, heuristic, compare_all: compareAll, goal }),
    })
  );
}

export async function generateBoard(
  difficulty: "easy" | "medium" | "hard" | "worst31" | "unsolvable"
): Promise<{ difficulty: string; board: number[]; solvable: boolean; inversions: number }> {
  return ensureOk(
    await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ difficulty }),
    })
  );
}

export async function explainMove(payload: {
  board: number[];
  next_board: number[];
  move_dir: string;
  moved_tile: number;
  step_index: number;
  total_steps: number;
  g: number;
  h_before: number;
  h_after: number;
  conflict_before: number;
  conflict_after: number;
}): Promise<MoveExplanation> {
  return ensureOk<MoveExplanation>(
    await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function sendChatMessage(
  message: string,
  board: number[],
  history: ChatMessage[],
  goal?: number[]
): Promise<{
  reply: string;
  tool_calls: { name: string; args: Record<string, unknown>; summary: string }[];
  mode: string;
  model: string | null;
  total_tokens: number;
  latency_ms: number;
}> {
  return ensureOk(
    await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        board,
        goal,
        history: history.map((m) => ({ role: m.role, content: m.content })),
      }),
    })
  );
}

export async function exportSolutionGif(steps: SolveStep[], goal?: number[]): Promise<Blob> {
  const res = await fetch("/api/export/gif", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ steps, goal }),
  });
  if (!res.ok) {
    throw new Error("GIF export failed.");
  }
  return await res.blob();
}

export async function fetchBenchmarks(): Promise<BenchmarksPayload> {
  return ensureOk<BenchmarksPayload>(await fetch("/api/benchmarks"));
}

export async function generateBoard15(
  difficulty: "easy" | "medium" | "hard"
): Promise<{
  difficulty: string;
  board: number[];
  solvable: boolean;
  inversions: number;
  blank_row_from_bottom: number;
}> {
  return ensureOk(
    await fetch("/api/puzzle15/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ difficulty }),
    })
  );
}

export async function solveBoard15(board: number[]): Promise<Solve15Result> {
  return ensureOk<Solve15Result>(
    await fetch("/api/puzzle15/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ board }),
    })
  );
}
