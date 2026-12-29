# Multi-modal AI 8-Puzzle Solver with Neural Network and LLM Integration

**Live Demo:** https://multimodal-ai-8-puzzle-solver.onrender.com · **Weights:** [v1.0.0 Release](https://github.com/solmon2004/Multi-modal-AI-8-Puzzle-Solver-with-Neural-Network-and-LLM-Integration/releases/tag/v1.0.0)

![End-to-End Multi-modal AI 8-Puzzle Solver Demo](docs/demo/solution_demo.gif)

A neuro-symbolic 8-Puzzle (and 4×4 15-Puzzle) solver combining a custom **PyTorch multi-domain digit classifier**, **OpenCV perspective rectification + automatic 0°/90°/180°/270° orientation detection**, **temperature-calibrated confidence gating**, **Gemini multimodal orchestration**, and **deterministic optimal search** (`BFS`, `A*`, `IDA*`) with an interactive **FastAPI + React** visualization studio.

> **Pretrained Weights (`v1.0.0`)**: Download `best_model.onnx` (`0.567 MB`), `best_model.pt`, and `temperature.json` directly from the [**v1.0.0 GitHub Release**](https://github.com/solmon2004/Multi-modal-AI-8-Puzzle-Solver-with-Neural-Network-and-LLM-Integration/releases/tag/v1.0.0) and place them inside `models/` to run locally without retraining.

## Architecture

```mermaid
flowchart TD
    A["Input Image (photo, screenshot, sample, webcam)"] --> B["OpenCV Board Detector & Perspective Rectifier"]
    B --> C["3x3 Tile Cropper (border erosion & polarity normalization)"]
    C --> D["PyTorch / ONNX Classifier (0=blank, 1-8)"]
    D --> E["Temperature Scaling (calibrated probabilities)"]
    E --> F{"Constraint Gate: unique 0..8, inversion parity, conf >= tau"}
    F -->|"Valid & High Confidence"| H["Deterministic Solver (BFS, A*, IDA*)"]
    F -->|"Uncertain / Invalid / Parity Fail"| G["Gemini Vision Verifier (Structured JSON)"]
    G --> H
    H --> I["Solution Trace (moves, g/h/f telemetry, comparisons)"]
    I --> J["Interactive React Studio (animations, Grad-CAM, GIF export)"]
    I --> K["Gemini Function-Calling Tutor (7 Python solver tools)"]
    K --> J
```

## Key Engineering Highlights

- **Custom Multi-Domain MNIST Dataset**: Official MNIST digits `1–8` (strictly preserving official train/test separation) + synthesized blank tile class `0` + printed digits across **font-family-disjoint** splits + realistic lighting, shadow, blur, border, polarity, and JPEG augmentations, plus a separate `vanilla_mnist` ablation baseline.
- **Model Comparison, Calibration & Explainability**: Side-by-side `MLPBaseline`, `PuzzleCNN`, and `CompactResNet` training with AdamW + CosineAnnealingLR, **temperature scaling** (ECE before/after + reliability diagram), **Grad-CAM** tile heatmaps, and **ONNX Runtime** export with numeric parity verification.
- **3-Tier Constraint-Aware Board Decoding + Auto-Orientation**: Compares Naive Argmax vs. **Hungarian optimal permutation assignment** (`scipy.optimize.linear_sum_assignment`) vs. **confidence/parity-gated Gemini Vision escalation**, plus local ONNX **`0°/90°/180°/270°` auto-orientation** (`21/21 = 100.0%` recovery on rotated demo boards) and manual `-90°/+90°/180°` controls.
- **Guaranteed Optimal Search (8-Puzzle & 15-Puzzle)**: Immutable state engine with inversion-count parity validation, **Standard (`123/456/78∅`) & Spiral (`123/8∅4/765`) goal presets** with 1-click parity recovery, `BFS`, `A*` (`misplaced`, `manhattan`, `manhattan_linear`), `IDA*` (31-move antipode verified), plus an interactive **4×4 15-Puzzle `IDA*` mode** (`inversions + blankRowFromBottom` parity theorem).
- **Grounded Gemini Integration**: Uses `google-genai` with Pydantic structured outputs, SQLite SHA-256 disk caching, retries, offline deterministic fallback (works without an API key), and a 7-tool function-calling tutor.
- **Pure-LLM vs. Hybrid Benchmark**: Empirically compares direct zero-shot / CoT Gemini solving against the neuro-symbolic solver across solution depths.

## Google Colab GPU Training (Recommended)

1. Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Google Colab and select a **T4 GPU** runtime.
2. Upload a zip of this repository (or set `REPO_URL` to your GitHub repo) and run all cells.
3. The notebook builds the datasets, trains all 3 architectures plus the vanilla-MNIST ablation, fits temperature scaling, exports ONNX, runs benchmarks, and downloads `multimodal_ai_8_puzzle_solver_colab_artifacts.zip`.
4. Extract the zip into the repository root so `models/`, `docs/benchmarks/`, `data/manifests/`, and `data/samples/` populate automatically.

## Local Quickstart

### 1. Backend Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install --no-deps -e .
```

Copy `.env.example` to `.env` and add your Google AI Studio key (never commit `.env`):

```env
GEMINI_API_KEY=your_key_here
```

To generate datasets & demo samples locally (optional if imported from Colab):

```bash
python scripts/build_dataset.py --quick   # remove --quick for full dataset
```

Start the FastAPI server:

```bash
uvicorn multimodal_ai_8_puzzle_solver.app.main:app --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Docker (Single Container)

```bash
docker compose up --build
```

Open `http://localhost:8000`.

### 4. One-Click Cloud Deployment (Render / Hugging Face Spaces)

The container honors `${PORT:-8000}`, automatically downloads the `v1.0.0` model weights during build when `models/best_model.onnx` is not present locally, and runs fast on free CPU tiers using the `0.567 MB` ONNX model:

- **Render**: Connect this repository and deploy directly from [render.yaml](render.yaml) (set `GEMINI_API_KEY` in the Render dashboard).
- **Hugging Face Spaces**: Create a Docker Space, point to this repo, and add `GEMINI_API_KEY` under Space Secrets (automatically binds port `7860`).

## Running Tests & Benchmarks

```bash
pytest -v
ruff check src scripts tests
mypy src/multimodal_ai_8_puzzle_solver
python scripts/run_benchmarks.py                        # offline tables & plots
python scripts/run_benchmarks.py --include-gemini-eval  # includes live Gemini baselines
```

All generated metrics and figures appear in `docs/benchmarks/` and render live inside the **Benchmarks & Ablations** tab of the web UI.

## Verified Results

All numbers below are reproducible from `notebooks/train_colab.ipynb` and `docs/benchmarks/BENCHMARKS.md`.

### Digit & Blank-Tile Classifiers (80,699 total tiles: 58,700 train / 10,799 val / 11,200 test, 80 disjoint fonts)

| Model | Dataset | Params | Test Acc | Test Macro-F1 | MNIST | Blank | Printed |
|---|---|---:|---:|---:|---:|---:|---:|
| `MLPBaseline` | `multidomain` | 235,785 | 96.37% | 96.43% | 98.53% | 100.0% | 92.20% |
| `PuzzleCNN` | `vanilla_mnist` | 148,009 | 99.64% | 99.64% | 99.59% | 100.0% | — |
| **`PuzzleCNN` (Deployed)** | **`multidomain`** | **148,009** | **99.71%** | **99.72%** | 99.56% | 100.0% | **99.88%** |
| `CompactResNet` | `multidomain` | 603,369 | 99.75% | 99.76% | 99.69% | 100.0% | 99.80% |

- **Calibration & Deployment (`PuzzleCNN`)**: Temperature scaling (`T = 0.6564`) cut ECE **21.5×** (`0.01565 → 0.000728`). Exported ONNX model is **0.567 MB** with PyTorch↔ONNX max diff `1.43e-6` and **3.57 ms** CPU inference for 9 tiles (**2.02×** faster than PyTorch CPU at `7.20 ms`).

### End-to-End Board Reconstruction (100 Unseen-Font OOD Boards: `clean_printed`, `dark_theme`, `skewed_photo`, `noisy_shadow`)

| Pipeline | Naive Tile Acc | Naive Exact Board | Hungarian Tile Acc | Hungarian Exact Board | Flagged for Gemini | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_vanilla_mnist` (ablation) | 93.00% | 57.0% | 99.78% | 99.0% | 80.0% | — |
| **`cnn_multidomain` (ONNX + Cal)** | **97.22%** | **75.0%** | **99.78%** | **99.0%** | **36.0%** | **17.3 ms** |

- All **7/7** demo boards in `data/samples/` (including `handwritten_mnist`, `skewed_photo`, `noisy_shadow`, and `unsolvable_parity`) decode **9/9 exact** with `0` flagged cells (`min_conf` `0.867–0.999`).
- Engineering fixes verified during evaluation: switching board contour selection from `RETR_EXTERNAL` to `RETR_TREE` with 3×3 grid-lattice edge scoring fixed outer-margin/canvas mis-crops on skewed & shadowed photos, and replacing `2×2` morphological opening with connected-component area filtering preserved thin serif crossbars (e.g., Bodoni MT digit `4`).

### Real-World Web OOD Boards (6 unseen Wikimedia Commons boards: blue sans-serif & 97×99 cluttered JPEG textbook grids)

| Decoder | Tile Acc | Full-Board Exact Match | Gemini Escalation Rate | Avg Tokens | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `naive` (CNN only) | 88.89% | 50.0% (3/6) | 0.0% | 0 | 10.7 ms |
| `hungarian` (CNN + perm repair) | 83.33% | 50.0% (3/6) | 0.0% | 0 | 9.8 ms |
| **`hybrid` (CNN + Parity Gate + Gemini Vision)** | **100.00%** | **100.0% (6/6)** | **66.7% (4/6)** | 1,421.5 | 1,666.7 ms |

> Both clean blue sans-serif web boards passed locally via ONNX CNN with zero LLM calls (`~10 ms`); all 4 low-res cluttered JPEG textbook boards — including one misread that passed tile confidence but failed **inversion-count parity** — triggered Gemini `gemini-3.5-flash-lite` Vision and were corrected to **6/6 exact**.

### Pure Gemini (`gemini-3.5-flash-lite`) vs. Hybrid Neuro-Symbolic (Depths 4, 8, 12, 16; n=12 puzzles)

| Method | Legal Move Rate | Solve Rate | Optimal Rate | Avg Latency | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| Pure Gemini (`zero_shot`) | 16.7% (2/12) | 0.0% (0/12) | 0.0% (0/12) | 2,503.6 ms | 228.0 |
| Pure Gemini (`cot`) | 16.7% (2/12) | 0.0% (0/12) | 0.0% (0/12) | 1,838.8 ms | 292.6 |
| **Hybrid (`A*` Manhattan + LC)** | **100.0% (12/12)** | **100.0% (12/12)** | **100.0% (12/12)** | **0.53 ms** | **0** |

### Optimal Search Engine Efficiency (Depth 20)

| Algorithm | Solve Rate | Avg Nodes Expanded | Avg Runtime (ms) |
|---|---:|---:|---:|
| `BFS` | 1.00 | 34,794.4 | 55.452 |
| `A* (Misplaced)` | 1.00 | 2,713.4 | 9.045 |
| `A* (Manhattan)` | 1.00 | 302.2 | 0.736 |
| **`A* (Manhattan + Linear Conflict)`** | **1.00** | **166.8** | **1.177** |
| `IDA* (Manhattan + Linear Conflict)` | 1.00 | 375.0 | 2.705 |

- Verified exact optimal 31-move worst-case antipode `(8, 6, 7, 2, 5, 4, 3, 0, 1)` solved via `IDA*` in `9,005` nodes (`215.5 ms`).

![Custom Multi-Domain Dataset Samples](docs/benchmarks/dataset_samples.png)
![Confusion Matrix](docs/benchmarks/confusion_matrix.png)
![Calibration Reliability Diagram](docs/benchmarks/reliability_diagram.png)
![Grad-CAM Spatial Attribution](docs/benchmarks/gradcam_showcase.png)
![Search Efficiency](docs/benchmarks/solver_efficiency.png)

## Real-World OOD Evaluation

See [data/real_eval/README.md](data/real_eval/README.md) to add labeled smartphone photos or web screenshots so real-world performance is tracked separately from synthetic unseen-font benchmarks.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Classifier backend, calibration info, Gemini mode |
| `GET` | `/api/samples` | Curated demo board gallery |
| `POST` | `/api/extract` | OpenCV localization, CNN/ONNX inference, Grad-CAM, constraint/Gemini decoding |
| `POST` | `/api/solve` | Optimal `BFS` / `A*` / `IDA*` solve + step telemetry + algorithm comparison |
| `POST` | `/api/generate` | Generate `easy`, `medium`, `hard`, `worst31`, or `unsolvable` boards |
| `POST` | `/api/explain` | Structured step explanation grounded in heuristic deltas |
| `POST` | `/api/chat` | Multi-turn Gemini function-calling tutor (with offline fallback) |
| `POST` | `/api/export/gif` | Export animated solution GIF |
| `POST` | `/api/puzzle15/generate` | Generate a solvable 4×4 15-Puzzle (`easy`/`medium`/`hard`) |
| `POST` | `/api/puzzle15/solve` | Optimal `IDA*` (Manhattan + Linear Conflict) 4×4 solver |
| `GET` | `/api/benchmarks` | Benchmark JSON summary and diagnostic figure URLs |

## Repository Structure

```text
multimodal-ai-8-puzzle-solver/
├── configs/           # data, training, and app YAML settings
├── data/              # manifests, demo samples, synthetic_eval, real_eval
├── docs/benchmarks/   # generated reports, tables, and diagnostic PNGs
├── frontend/          # React + Vite + Tailwind + TypeScript UI
├── models/            # PyTorch (.pt), ONNX (.onnx), and temperature.json
├── notebooks/         # Google Colab T4 GPU training notebook
├── scripts/           # build_dataset, train, calibrate_and_export, run_benchmarks
├── src/multimodal_ai_8_puzzle_solver/       # solver, data, models, vision, llm, app
└── tests/             # offline unit & FastAPI integration tests
```
