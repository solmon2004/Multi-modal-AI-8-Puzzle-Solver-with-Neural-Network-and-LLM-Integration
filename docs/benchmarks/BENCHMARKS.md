# Benchmark & Ablation Report

Generated: `2026-12-29 11:06:21`

## 1. Classifier & Dataset Ablation

| Run | Model | Dataset | Params | Val Macro-F1 | Test Acc | Test Macro-F1 | Train Time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `cnn_multidomain` | cnn | multidomain | 148,009 | 0.9969 | 0.9970 | 0.9972 | 100.67 |
| `cnn_vanilla_mnist` | cnn | vanilla_mnist | 148,009 | 0.9972 | 0.9964 | 0.9964 | 45.72 |
| `mlp_multidomain` | mlp | multidomain | 235,785 | 0.9652 | 0.9637 | 0.9643 | 51.42 |
| `resnet_multidomain` | resnet | multidomain | 603,369 | 0.9977 | 0.9975 | 0.9976 | 137.44 |

## 2. End-to-End Board Reconstruction

### Synthetic OOD Boards (unseen font families & MNIST test split)

| Decoder | Boards | Tile Acc | Full-Board Exact Match | Gemini Escalation Rate | Avg Tokens | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 100 | 0.9722 | 0.7500 | 0.0000 | 0.0 | 16.49 |
| `hungarian` | 100 | 0.9978 | 0.9900 | 0.0000 | 0.0 | 17.3 |

### Real Photograph OOD Boards (`data/real_eval/`)

| Decoder | Boards | Tile Acc | Full-Board Exact Match | Gemini Escalation Rate | Avg Tokens | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 6 | 0.8889 | 0.5000 | 0.0000 | 0.0 | 10.73 |
| `hungarian` | 6 | 0.8333 | 0.5000 | 0.0000 | 0.0 | 9.81 |
| `hybrid` | 6 | 1.0000 | 1.0000 | 0.6667 | 1421.5 | 1666.66 |

## 3. Search Engine Efficiency

| Depth | Algorithm | Solve Rate | Avg Nodes Expanded | Avg Runtime (ms) |
|---:|---|---:|---:|---:|
| 4 | BFS | 1.00 | 14.4 | 0.029 |
| 4 | A* (Misplaced) | 1.00 | 4.2 | 0.027 |
| 4 | A* (Manhattan) | 1.00 | 4.0 | 0.019 |
| 4 | A* (Manhattan+LC) | 1.00 | 4.0 | 0.066 |
| 4 | IDA* (Manhattan+LC) | 1.00 | 4.0 | 0.059 |
| 8 | BFS | 1.00 | 142.6 | 0.179 |
| 8 | A* (Misplaced) | 1.00 | 10.4 | 0.045 |
| 8 | A* (Manhattan) | 1.00 | 8.4 | 0.030 |
| 8 | A* (Manhattan+LC) | 1.00 | 8.4 | 0.105 |
| 8 | IDA* (Manhattan+LC) | 1.00 | 8.4 | 0.091 |
| 12 | BFS | 1.00 | 1,043.2 | 1.486 |
| 12 | A* (Misplaced) | 1.00 | 65.0 | 0.255 |
| 12 | A* (Manhattan) | 1.00 | 22.0 | 0.071 |
| 12 | A* (Manhattan+LC) | 1.00 | 21.0 | 0.195 |
| 12 | IDA* (Manhattan+LC) | 1.00 | 27.4 | 0.217 |
| 16 | BFS | 1.00 | 6,608.4 | 9.184 |
| 16 | A* (Misplaced) | 1.00 | 450.0 | 1.861 |
| 16 | A* (Manhattan) | 1.00 | 122.6 | 0.350 |
| 16 | A* (Manhattan+LC) | 1.00 | 73.2 | 0.639 |
| 16 | IDA* (Manhattan+LC) | 1.00 | 148.0 | 1.339 |
| 20 | BFS | 1.00 | 34,794.4 | 55.452 |
| 20 | A* (Misplaced) | 1.00 | 2,713.4 | 9.045 |
| 20 | A* (Manhattan) | 1.00 | 302.2 | 0.736 |
| 20 | A* (Manhattan+LC) | 1.00 | 166.8 | 1.177 |
| 20 | IDA* (Manhattan+LC) | 1.00 | 375.0 | 2.705 |

## 4. Pure Gemini vs. Neuro-Symbolic Hybrid

| Depth | Method | Legal Rate | Solve Rate | Optimal Rate | Avg Latency (ms) | Avg Tokens |
|---:|---|---:|---:|---:|---:|---:|
| 4 | `zero_shot` | 0.33 | 0.00 | 0.00 | 2679.95 | 218.0 |
| 4 | `cot` | 0.00 | 0.00 | 0.00 | 2116.03 | 288.0 |
| 4 | `hybrid_astar` | 1.00 | 1.00 | 1.00 | 0.05 | 0.0 |
| 8 | `zero_shot` | 0.00 | 0.00 | 0.00 | 2048.46 | 241.7 |
| 8 | `cot` | 0.00 | 0.00 | 0.00 | 1126.12 | 291.3 |
| 8 | `hybrid_astar` | 1.00 | 1.00 | 1.00 | 0.09 | 0.0 |
| 12 | `zero_shot` | 0.00 | 0.00 | 0.00 | 1433.75 | 211.3 |
| 12 | `cot` | 0.33 | 0.00 | 0.00 | 2119.01 | 288.0 |
| 12 | `hybrid_astar` | 1.00 | 1.00 | 1.00 | 0.56 | 0.0 |
| 16 | `zero_shot` | 0.33 | 0.00 | 0.00 | 3852.22 | 241.0 |
| 16 | `cot` | 0.33 | 0.00 | 0.00 | 1994.15 | 303.0 |
| 16 | `hybrid_astar` | 1.00 | 1.00 | 1.00 | 1.27 | 0.0 |

_Parity validator self-check passed during report generation._
