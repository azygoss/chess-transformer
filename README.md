# ChessTransformer (9.24M Parameters)

A **9.24M-parameter** dual-head 64-square Board Transformer trained on **36.94M public Lichess positions** (30.01M Stockfish cloud evaluations + 6.93M Lichess tactical puzzles) over 7 hours on a single NVIDIA Tesla T4 (`73.62M` position-steps). Designed to excel at **both** **Searchless (0-search / 1-ply)** play and **PUCT MCTS**.

- **Open-Source Model Weights (Hugging Face, MIT):** `https://huggingface.co/azygod/chess-transformer-9m`
- **Open-Source Dataset (Hugging Face, CC0-1.0):** `https://huggingface.co/datasets/azygod/chess-transformer-37m`

## Architecture

- **Parameters:** `9,241,158` (`9.24M`)
- **Input:** Canonical side-to-move 64-square token sequence (`piece_emb` + `square_emb` + `castling_proj` + branchless `ep_emb`)
- **Backbone:** 12-layer Pre-RMSNorm Transformer (`d_model=256`, `n_heads=8`, `d_ff=640` SwiGLU, QK-Norm, 2D RoPE on `(rank, file)`)
- **Policy Head:** LC0 BT4-style Bilinear Attention Policy Head (`d_policy=128`) over all `1,858` canonical chess moves (including all 66 underpromotions)
- **Value Head:** 4-query Attention-Pooled WDL `[Win, Draw, Loss]` head + auxiliary scalar `tanh(cp / 600)` head

## Benchmarks

### 1. Held-out Validation Set (`30,000` leak-free Stockfish positions)
| Metric | Value |
|---|---:|
| Policy Top-1 Accuracy | **54.30%** |
| Policy Top-3 Accuracy | **83.01%** |
| Policy Top-5 Accuracy | **91.99%** |
| Policy Cross-Entropy | **1.3740** |
| Raw Unmasked Legal Move Rate | **100.00%** (1,200 / 1,200) |
| WDL Accuracy | **85.13%** |
| Win-Prob Brier Score | **0.0123** |
| Centipawn MAE (non-mate) | **80.2 cp** |

### 2. Stockfish 17.1 Match Tournament (Balanced White/Black, 12 Standard Openings)
| Mode | Pooled Elo Estimate (95% CI) | Notable Match Results |
|---|---:|---|
| **Searchless (1-ply)** | **2,150 ± 108** | `+20=0-0` vs SF-1320, `+19=1-0` vs SF-1500, `+17=3-0` vs SF-1700, `+11=6-3` vs SF-1900, `+10=7-3` vs SF-2100 |
| **MCTS (100 sims)** | **2,475 ± 128** | `+19=1-0` vs SF-1500, `+18=1-1` vs SF-1800, `+14=5-1` vs SF-2100, `+11=8-1` vs SF-2400 |
| **MCTS (400 sims)** | **2,835 ± 215** | `+10=0-0` vs SF-1800, `+9=1-0` vs SF-2100, `+9=1-0` vs SF-2400, `+8=0-2` vs SF-2600 |

### 3. Held-out Lichess Tactical Puzzles (6 Elo Buckets)
| Rating Bucket | Searchless Full Solve (n=200) | Searchless 1st Move | MCTS-100 Full Solve (n=40) | MCTS-100 1st Move |
|---|---:|---:|---:|---:|
| `< 1200` | 99.0% | 99.0% | 100.0% | 100.0% |
| `1200–1500` | 92.0% | 94.5% | 95.0% | 95.0% |
| `1500–1800` | 84.5% | 89.0% | 95.0% | 97.5% |
| `1800–2100` | 70.0% | 84.5% | 82.5% | 87.5% |
| `2100–2400` | 49.0% | 65.5% | 70.0% | 80.0% |
| `2400+` | 26.5% | 70.0% | 35.0% | 82.5% |
| **Overall** | **70.2%** | **83.8%** | **79.6%** | **90.4%** |

### 4. Inference Speed (Tesla T4 FP16)
- Batch 1: `15.46 ms` (`64.7 pos/s`)
- Batch 64: `23.07 ms` (`2,774 pos/s`)
- Batch 512: `173.03 ms` (`2,959 pos/s`)
- MCTS (200 sims): `466.2 ms/move`

## Quick Start

```bash
# 1. Prepare dataset
python scripts/prepare_data.py --eval-positions 30000000 --max-puzzles 3000000

# 2. Train (Stage 1 + Stage 2 high-depth annealing)
python scripts/train.py --stage-name stage1 --max-hours 5.5 --batch-size 1024 --lr 1.5e-3
python scripts/train.py --stage-name stage2 --resume checkpoints/stage1_best.pt --shard-prefix train_eval_ --min-depth 24 --max-hours 1.5 --lr 2e-4 --min-lr 1e-5

# 3. Play via UCI
python -m chess_transformer.uci --checkpoint checkpoints/stage2_latest.pt --mode mcts --simulations 200

# 4. Play via Web UI
python web/server.py --checkpoint checkpoints/stage2_latest.pt --port 8080

# 5. Run full benchmarks
python scripts/benchmark.py --checkpoint checkpoints/stage2_latest.pt
```
