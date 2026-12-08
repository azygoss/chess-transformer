# ChessTransformer (9.24M)

<p align="center">
  <a href="https://huggingface.co/azygod/chess-transformer-9m"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/datasets/azygod/chess-transformer-37m"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset%20(37M)-blue" alt="Hugging Face Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Params-9.24M-informational" alt="9.24M Parameters">
  <img src="https://img.shields.io/badge/Searchless-2150%20Elo-orange" alt="Searchless 2150 Elo">
  <img src="https://img.shields.io/badge/MCTS--400-2835%20Elo-red" alt="MCTS-400 2835 Elo">
</p>

A compact **9.24M-parameter** dual-head 64-square Board Transformer for chess, trained from scratch on **[36.94M public Lichess positions](https://huggingface.co/datasets/azygod/chess-transformer-37m)** (30.01M Stockfish cloud evaluations + 6.93M tactical puzzles) in 7 hours on a single NVIDIA Tesla T4 (`73.62M` position-steps).

Engineered to excel at **both**:
- **Searchless (0-search / 1-ply) play:** **~2,150 ± 108 Elo** vs. Stockfish 17.1, **100.0% raw unmasked legal move rate**, **70.2%** full solve rate on held-out Lichess tactical puzzles.
- **PUCT MCTS (Policy + WDL Value):** **~2,475 ± 128 Elo** at 100 simulations and **~2,835 ± 215 Elo** at 400 simulations vs. Stockfish 17.1.

<p align="center">
  <img src="assets/web_ui.png" alt="ChessTransformer 9.2M Interactive Web UI" width="820">
</p>

---

## Links

| Resource | Link | License |
|---|---|---|
| **Pretrained Weights (Hugging Face)** | [azygod/chess-transformer-9m](https://huggingface.co/azygod/chess-transformer-9m) | MIT |
| **36.94M Dataset (Hugging Face)** | [azygod/chess-transformer-37m](https://huggingface.co/datasets/azygod/chess-transformer-37m) | CC0-1.0 |
| **Source Code & Web UI (GitHub)** | [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer) | MIT |

---

## Architecture

| Component | Specification |
|---|---|
| Total Parameters | `9,241,158` (**9.241M**) |
| Input Representation | Canonical side-to-move 64-square token sequence (`piece_emb[0..12]` + `square_emb[0..63]` + `castling_proj[4]` + branchless `ep_emb[0..8]`) |
| Backbone | 12-layer Pre-RMSNorm Transformer (`d_model=256`, `n_heads=8`, `d_ff=640` SwiGLU) |
| Attention & Position | 2D Rotary Position Embeddings (2D RoPE) over `(rank, file)`, QK-Norm, Fused SDPA |
| Policy Head | LC0 BT4-style Bilinear Attention Policy Head (`d_policy=128`) over all `1,858` canonical chess moves (including all 66 underpromotions) |
| Value Head | 4-query Attention-Pooled WDL `[Win, Draw, Loss]` head + auxiliary scalar `tanh(cp / 600)` centipawn head |

---

## Benchmarks

### 1. Held-out Validation Set (`30,000` leak-free Stockfish positions)
| Metric | Value |
|---|---:|
| Policy Top-1 Accuracy | **54.30%** |
| Policy Top-3 Accuracy | **83.01%** |
| Policy Top-5 Accuracy | **91.99%** |
| Policy Cross-Entropy | **1.3740** |
| Raw Unmasked Legal Move Rate | **100.00%** (`1,200 / 1,200`) |
| WDL Accuracy | **85.13%** |
| Win-Prob Brier Score | **0.0123** |
| Centipawn MAE (non-mate) | **80.2 cp** |

### 2. Stockfish 17.1 Match Tournament (Balanced White/Black, 12 Standard Openings)
| Mode | Pooled Elo Estimate (95% CI) | Match Results (`+W =D -L`) |
|---|---:|---|
| **Searchless (1-ply)** | **2,150 ± 108** | SF-1320: `+20=0-0`, SF-1500: `+19=1-0`, SF-1700: `+17=3-0`, SF-1900: `+11=6-3`, SF-2100: `+10=7-3` |
| **MCTS (100 sims)** | **2,475 ± 128** | SF-1500: `+19=1-0`, SF-1800: `+18=1-1`, SF-2100: `+14=5-1`, SF-2400: `+11=8-1` |
| **MCTS (400 sims)** | **2,835 ± 215** | SF-1800: `+10=0-0`, SF-2100: `+9=1-0`, SF-2400: `+9=1-0`, SF-2600: `+8=0-2` |

*Note: The MCTS-400 tournament used 10 games per Stockfish level (40 games total), resulting in a wider ±215 Elo 95% confidence interval.*

### 3. Held-out Lichess Tactical Puzzles (6 Rating Buckets)
| Rating Bucket | Searchless Full Solve (`n=200`) | Searchless 1st Move | MCTS-100 Full Solve (`n=40`) | MCTS-100 1st Move |
|---|---:|---:|---:|---:|
| `< 1200` | 99.0% | 99.0% | 100.0% | 100.0% |
| `1200–1500` | 92.0% | 94.5% | 95.0% | 95.0% |
| `1500–1800` | 84.5% | 89.0% | 95.0% | 97.5% |
| `1800–2100` | 70.0% | 84.5% | 82.5% | 87.5% |
| `2100–2400` | 49.0% | 65.5% | 70.0% | 80.0% |
| `2400+` | 26.5% | 70.0% | 35.0% | 82.5% |
| **Overall** | **70.2%** | **83.8%** | **79.6%** | **90.4%** |

### 4. Inference Speed (Tesla T4 FP16)
| Batch / Mode | Latency | Throughput |
|---|---:|---:|
| Batch 1 (Searchless) | `15.46 ms` | `64.7 pos/s` |
| Batch 8 | `15.12 ms` | `529.3 pos/s` |
| Batch 64 | `23.07 ms` | `2,774.1 pos/s` |
| Batch 512 | `173.03 ms` | `2,959.0 pos/s` |
| MCTS (200 sims) | `466.2 ms/move` | — |

---

## Quick Start

### Install
```bash
git clone https://github.com/azygoss/chess-transformer.git
cd chess-transformer
pip install -r requirements.txt
```

### Run Pretrained Weights Directly from Hugging Face
```python
import chess
import torch
from huggingface_hub import hf_hub_download
from chess_transformer.search import ChessEngine

weights = hf_hub_download("azygod/chess-transformer-9m", "model.safetensors")
config = hf_hub_download("azygod/chess-transformer-9m", "config.json")

device = "cuda" if torch.cuda.is_available() else "cpu"
engine = ChessEngine.from_safetensors(weights, config, device=device, use_fp16=(device == "cuda"))

board = chess.Board()
board.push_san("e4")

print("Searchless:", engine.searchless(board).best_move.uci())
print("MCTS-200:  ", engine.mcts(board, num_simulations=200).best_move.uci())
```

### Play via Interactive Web UI
```bash
python web/server.py --checkpoint /path/to/model.safetensors --port 8080
```

### Play via UCI (Arena, CuteChess, Nibbler, Lichess Bot)
```bash
python -m chess_transformer.uci --checkpoint /path/to/model.safetensors --mode mcts --simulations 200
```

### Reproduce Training & Benchmarks
```bash
# 1. Prepare 36.94M dataset (or download pre-sharded from Hugging Face: azygod/chess-transformer-37m)
python scripts/prepare_data.py --eval-positions 30000000 --max-puzzles 3000000

# 2. Stage 1 training (5.5h) + Stage 2 high-depth annealing (1.5h)
python scripts/train.py --stage-name stage1 --max-hours 5.5 --batch-size 1024 --lr 1.5e-3
python scripts/train.py --stage-name stage2 --resume checkpoints/stage1_best.pt --shard-prefix train_eval_ --min-depth 24 --max-hours 1.5 --lr 2e-4 --min-lr 1e-5

# 3. Full benchmark suite (validation, puzzles, Stockfish 17.1 Elo, latency)
python scripts/benchmark.py --checkpoint checkpoints/stage2_latest.pt
```

---

## Repository Structure

```text
chess-transformer/
├── chess_transformer/
│   ├── encoding.py       # Canonical board encoder, exact 1,858-move vocabulary, WDL conversion
│   ├── model.py          # 9.24M 12L 2D-RoPE Board Transformer + Bilinear Policy & WDL Value heads
│   ├── dataset.py        # 80-byte memory-mapped shard format & high-throughput ShardBatchStream
│   ├── search.py         # Searchless evaluator & GPU-batched PUCT MCTS with transposition cache
│   └── uci.py            # UCI protocol interface (Searchless + MCTS)
├── scripts/
│   ├── prepare_data.py   # Lichess eval + puzzle streaming downloader & shard builder
│   ├── train.py          # FP16 torch.compile training loop with fused AdamW + EMA
│   ├── benchmark.py      # Validation, 6-bucket puzzle suite, Stockfish 17.1 tournament, throughput
│   ├── publish_hf.py     # Model export & Hugging Face Model Card publisher
│   └── publish_hf_dataset.py # Dataset Parquet + shard exporter & HF Dataset Card publisher
├── web/
│   ├── server.py         # FastAPI backend (/api/info, /api/legal, /api/push, /api/move)
│   └── static/index.html # Interactive dark-mode board with WDL bar & candidate moves
├── results/              # Saved benchmark JSON & dataset summary
├── assets/web_ui.png     # Web UI preview screenshot
└── LICENSE               # MIT License
```

---

## Citation

```bibtex
@misc{chesstransformer9m2026,
  title  = {ChessTransformer-9.2M: A Compact Dual-Head Board Transformer for Searchless and MCTS Chess},
  author = {Berk (azygoss / azygod)},
  year   = {2026},
  url    = {https://github.com/azygoss/chess-transformer}
}
```
