export interface HealthStatus {
  status: string;
  classifier: {
    ready: boolean;
    backend: string;
    model_name: string;
    dataset_name: string;
    num_params: number;
    temperature: number;
    ece_before: number | null;
    ece_after: number | null;
    gradcam_supported: boolean;
  };
  gemini: {
    enabled: boolean;
    model: string;
    vision_model: string;
    mode: string;
  };
  confidence_threshold: number;
  sample_count: number;
  benchmarks_available: boolean;
}

export interface SampleItem {
  id: string;
  title: string;
  style: string;
  filename: string;
  board: number[];
  solvable: boolean;
  source: string;
  url: string;
}

export interface TileInfo {
  index: number;
  row: number;
  col: number;
  predicted: number;
  cnn_naive: number;
  cnn_hungarian: number;
  confidence: number;
  top3: { digit: number; prob: number }[];
  flagged: boolean;
  verified_by_gemini: boolean;
  is_likely_blank: boolean;
  ink_ratio: number;
  pixel_std: number;
  preview_b64: string;
  model_input_b64: string;
  gradcam_b64: string | null;
}

export interface ExtractionResult {
  corners: number[][];
  detection_strategy: string;
  detection_confidence: number;
  image_width: number;
  image_height: number;
  warped_board_b64: string;
  naive_board: number[];
  hungarian_board: number[];
  final_board: number[];
  decoder_mode: string;
  per_tile_confidence: number[];
  min_confidence: number;
  flagged_cells: number[];
  is_valid_permutation: boolean;
  is_solvable: boolean;
  inversion_count: number;
  escalated_to_gemini: boolean;
  escalation_reason: string | null;
  gemini_used_model: string | null;
  gemini_notes: string | null;
  gemini_tokens: number;
  auto_rotated_deg?: number;
  tiles: TileInfo[];
  latency_ms: number;
}

export interface SolveStep {
  index: number;
  board: number[];
  move: string | null;
  moved_tile: number | null;
  description: string;
  g: number;
  h: number;
  f: number;
  manhattan: number;
  linear_conflicts: number;
  tile_distances: number[];
}

export interface AlgorithmComparisonRow {
  label: string;
  algorithm: string;
  heuristic: string;
  solved: boolean;
  status: string;
  solution_length: number | null;
  nodes_expanded: number;
  nodes_generated: number;
  peak_frontier: number;
  runtime_ms: number;
  effective_branching_factor: number;
}

export interface SolveResult {
  solved: boolean;
  solvable: boolean;
  algorithm: string;
  heuristic: string;
  status: string;
  start_board: number[];
  goal_board: number[];
  solution_length: number;
  moves: string[];
  moved_tiles: number[];
  steps: SolveStep[];
  nodes_expanded: number;
  nodes_generated: number;
  peak_frontier: number;
  runtime_ms: number;
  effective_branching_factor: number;
  inversions: number;
  error: string | null;
  comparison: AlgorithmComparisonRow[];
  alt_goal_solvable?: { standard: boolean; spiral: boolean };
}

export interface MoveExplanation {
  headline: string;
  explanation: string;
  strategic_goal: string;
  source: string;
  model: string | null;
  total_tokens: number;
}

export interface ToolCallLog {
  name: string;
  args: Record<string, unknown>;
  summary: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  tool_calls?: ToolCallLog[];
  mode?: string;
  latency_ms?: number;
  total_tokens?: number;
}

export interface BenchmarksPayload {
  available: boolean;
  summary: {
    generated_at: string;
    calibration: {
      model_name: string;
      temperature: number;
      ece_before: number;
      ece_after: number;
      onnx_size_mb: number;
      pt_latency_9tiles_ms: number;
      onnx_latency_9tiles_ms: number;
      parity: { passed: boolean; max_abs_diff: number };
    } | null;
    models: {
      run: string;
      model: string;
      dataset: string;
      params: number;
      val_macro_f1: number;
      test_accuracy: number;
      test_macro_f1: number;
      per_domain_accuracy: Record<string, number>;
      train_time_s: number;
    }[];
    decoders: {
      synthetic_ood: DecoderRow[];
      real_photo_ood: DecoderRow[];
    };
    solvers: {
      depth: number;
      algorithm: string;
      solve_rate: number;
      avg_nodes_expanded: number | null;
      avg_runtime_ms: number | null;
    }[];
    pure_llm_vs_hybrid: {
      depth: number;
      method: string;
      legal_rate: number;
      solve_rate: number;
      optimal_rate: number;
      avg_latency_ms: number;
      avg_tokens: number;
    }[];
  } | null;
  artifacts: { name: string; filename: string; url: string }[];
}

export interface DecoderRow {
  decoder: string;
  boards: number;
  tile_accuracy: number;
  full_board_exact_match: number;
  escalation_rate: number;
  avg_tokens: number;
  avg_latency_ms: number;
}

export interface Solve15Step {
  index: number;
  board: number[];
  move: string | null;
  moved_tile: number | null;
  description: string;
  g: number;
  h: number;
  f: number;
}

export interface Solve15Result {
  solved: boolean;
  solvable: boolean;
  status: string;
  start_board: number[];
  goal_board: number[];
  solution_length: number;
  moves: string[];
  moved_tiles: number[];
  steps: Solve15Step[];
  nodes_expanded: number;
  runtime_ms: number;
  inversions: number;
  blank_row_from_bottom: number;
  error: string | null;
}
