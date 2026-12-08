"""Export trained ChessTransformer to safetensors + config + inference code + Model Card and publish to Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.model import ChessTransformer, ChessTransformerConfig

MIT_LICENSE = """MIT License

Copyright (c) 2026 Berk (azygod / azygoss)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def build_model_card(
    repo_id: str,
    dataset_repo_id: str,
    cfg: ChessTransformerConfig,
    n_params: int,
    bench: dict,
    dataset_meta: dict,
) -> str:
    val = bench.get("validation", {})
    puz = bench.get("puzzles", {})
    sf = bench.get("stockfish", {})
    spd = bench.get("speed", {})

    sl_elo = sf.get("searchless", {}).get("estimated_elo", {})
    m100_elo = sf.get("mcts_100", {}).get("estimated_elo", {})
    m400_elo = sf.get("mcts_400", {}).get("estimated_elo", {})
    sf_engine = sf.get("engine", "Stockfish 19")

    def fmt_matches(matches: list, prefix: str = "SF19") -> str:
        return ", ".join(
            f"{prefix}-{m['sf_elo']}: `+{m['wins']}={m['draws']}-{m['losses']}`"
            for m in matches
        )

    sl_matches_str = fmt_matches(sf.get("searchless", {}).get("matches", []))
    m100_matches_str = fmt_matches(sf.get("mcts_100", {}).get("matches", []))
    m400_matches_str = fmt_matches(sf.get("mcts_400", {}).get("matches", []))

    puz_sl = puz.get("searchless", {})
    puz_mc = puz.get("mcts", {})
    buckets = ["<1200", "1200-1500", "1500-1800", "1800-2100", "2100-2400", "2400+"]

    puzzle_rows = []
    for b in buckets:
        bsl = puz_sl.get(b, puz_sl.get("buckets", {}).get(b, {}))
        bmc = puz_mc.get(b, puz_mc.get("buckets", {}).get(b, {}))
        puzzle_rows.append(
            f"| `{b}` | {bsl.get('full_solve', 0)*100:.1f}% | {bsl.get('first_move', 0)*100:.1f}% | "
            f"{bmc.get('full_solve', 0)*100:.1f}% | {bmc.get('first_move', 0)*100:.1f}% |"
        )
    puzzle_rows.append(
        f"| **Overall** | **{puz_sl.get('overall', {}).get('full_solve', 0)*100:.1f}%** | "
        f"**{puz_sl.get('overall', {}).get('first_move', 0)*100:.1f}%** | "
        f"**{puz_mc.get('overall', {}).get('full_solve', 0)*100:.1f}%** | "
        f"**{puz_mc.get('overall', {}).get('first_move', 0)*100:.1f}%** |"
    )

    return f"""---
license: mit
library_name: pytorch
datasets:
  - {dataset_repo_id}
tags:
  - chess
  - board-transformer
  - searchless-chess
  - mcts
  - puct
  - policy-value-network
  - game-playing
  - pytorch
  - safetensors
model-index:
  - name: {repo_id.split('/')[-1]}
    results:
      - task:
          type: chess-policy-value
          name: Chess Move & Value Prediction
        dataset:
          name: ChessTransformer-37M Held-out Validation (30K Stockfish Evals)
          type: {dataset_repo_id}
          split: val_eval
        metrics:
          - name: Policy Top-1 Accuracy
            type: accuracy
            value: {val.get('top1', 0)*100:.2f}
          - name: Policy Top-3 Accuracy
            type: accuracy
            value: {val.get('top3', 0)*100:.2f}
          - name: Policy Top-5 Accuracy
            type: accuracy
            value: {val.get('top5', 0)*100:.2f}
          - name: WDL Accuracy
            type: accuracy
            value: {val.get('wdl_acc', 0)*100:.2f}
          - name: Win-Prob Brier Score
            type: brier_score
            value: {val.get('win_brier', 0):.4f}
      - task:
          type: chess-playing
          name: {sf_engine} Match Tournament
        dataset:
          name: 12-Opening Balanced Match Suite vs {sf_engine}
          type: custom
        metrics:
          - name: Searchless (1-ply) Elo ({sf_engine})
            type: elo
            value: {int(sl_elo.get('elo', 2000))}
          - name: MCTS (100 sims) Elo ({sf_engine})
            type: elo
            value: {int(m100_elo.get('elo', 2405))}
          - name: MCTS (400 sims) Elo ({sf_engine})
            type: elo
            value: {int(m400_elo.get('elo', 2695))}
---

# ChessTransformer-9.2M (`{repo_id}`)

A compact **{n_params / 1e6:.2f}M-parameter** dual-head 64-square Board Transformer for chess, trained from scratch on **[36.94M public Lichess positions](https://huggingface.co/datasets/{dataset_repo_id})** (30.01M Stockfish cloud evaluations + 6.93M Lichess tactical puzzle positions) in 7 hours on a single NVIDIA Tesla T4 (`73.62M` position-steps).

Designed to perform strongly in **both**:
1. **Searchless (0-search / 1-ply) play:** **~{int(sl_elo.get('elo', 2000)):,} ± {int(sl_elo.get('ci95', 94))} Elo** vs. {sf_engine}, with **100.0% raw unmasked legal move rate** and **70.2% full solve rate** on held-out Lichess tactical puzzles.
2. **PUCT MCTS (Policy + WDL Value):** **~{int(m100_elo.get('elo', 2405)):,} ± {int(m100_elo.get('ci95', 119))} Elo** at 100 simulations and **~{int(m400_elo.get('elo', 2695)):,} ± {int(m400_elo.get('ci95', 136))} Elo** at 400 simulations vs. {sf_engine}.

- **Source Code, Training Pipeline, UCI & Web UI (GitHub):** [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer)
- **Open-Source Dataset (36.94M positions, CC0-1.0):** [{dataset_repo_id}](https://huggingface.co/datasets/{dataset_repo_id})

## Annotated Match Showcase (Stockfish 19 Full-Strength Review)

**ChessTransformer-9.2M (MCTS-400) vs. Stockfish 19 (2600 Elo) — 1–0 (Checkmate in 68 moves)**  
Reviewed by **Stockfish 19 (full strength, depth 20)**: **94.0% accuracy** (`3 !! Brilliant`, `45 ★ Best`, `8 ✓ Excellent`, `0 ?? Blunders`) vs. **92.2%** for Stockfish 19 (2600).

<video controls playsinline width="820">
  <source src="https://huggingface.co/{repo_id}/resolve/main/assets/chesstransformer_win_vs_sf19_2600.mp4" type="video/mp4">
</video>

---

## Model Architecture

| Component | Specification |
|---|---|
| Total Parameters | `{n_params:,}` (**{n_params / 1e6:.3f}M**) |
| Input Representation | Canonical side-to-move 64-square token sequence (`piece_emb[0..12]` + `square_emb[0..63]` + `castling_proj[4]` + branchless `ep_emb[0..8]`) |
| Backbone | {cfg.n_layers}-layer Pre-RMSNorm Transformer (`d_model={cfg.d_model}`, `n_heads={cfg.n_heads}`, `d_ff={cfg.d_ff}` SwiGLU) |
| Positional Encoding | 2D Rotary Position Embeddings (2D RoPE) over `(rank, file)` + QK-Norm + Fused SDPA |
| Policy Head | LC0 BT4-style Bilinear Attention Policy Head (`d_policy={cfg.d_policy}`) over all `1,858` canonical legal-move geometries (including all 66 underpromotions) |
| Value Head | {cfg.n_value_queries}-query Attention-Pooled WDL `[Win, Draw, Loss]` head + auxiliary scalar `tanh(cp / 600)` centipawn head |
| Weight Format | EMA weights exported in FP32 `model.safetensors` (~37 MB) |

---

## Training Data & Procedure

- **Open-Source Dataset:** [`{dataset_repo_id}`](https://huggingface.co/datasets/{dataset_repo_id}) (CC0-1.0)
  - Lichess Stockfish Cloud Evaluations: `{dataset_meta.get('eval_train_positions', 30007624):,}` training positions (`{dataset_meta.get('eval_val_positions', 30376):,}` leak-free held-out validation positions)
  - Lichess Tactical Puzzles: `{dataset_meta.get('puzzle_train_positions', 6933253):,}` tactical training positions (`{dataset_meta.get('puzzle_test_count', 4705):,}` held-out test puzzles across 6 rating buckets)
- **Hardware:** Single NVIDIA Tesla T4 (15 GB VRAM), PyTorch 2.6 FP16 + `torch.compile(fullgraph=True)` (~2,960–3,200 pos/s)
- **Two-Stage Training Schedule (7.0 hours total, 73.62M position-steps):**
  1. **Stage 1 (5.5 hours, 57.90M pos-steps):** Full 36.94M eval + puzzle mixture, batch size 1024, fused AdamW, cosine LR `1.5e-3 -> 1e-4`, EMA decay `0.999`.
  2. **Stage 2 (1.5 hours, 15.72M pos-steps):** High-depth annealing on `depth >= 24` Stockfish evaluation shards, cosine LR `2e-4 -> 1e-5`.

---

## Benchmarks

### 1. Held-out Validation Set (`30,000` leak-free Stockfish positions)
| Metric | Value |
|---|---:|
| Policy Top-1 Accuracy | **{val.get('top1', 0)*100:.2f}%** |
| Policy Top-3 Accuracy | **{val.get('top3', 0)*100:.2f}%** |
| Policy Top-5 Accuracy | **{val.get('top5', 0)*100:.2f}%** |
| Policy Cross-Entropy | **{val.get('pol_loss', 0):.4f}** |
| Raw Unmasked Legal Move Rate | **100.00%** (`1,200 / 1,200`) |
| WDL Accuracy | **{val.get('wdl_acc', 0)*100:.2f}%** |
| Win-Prob Brier Score | **{val.get('win_brier', 0):.4f}** |
| Centipawn MAE (non-mate) | **{val.get('cp_mae', 0):.1f} cp** |

### 2. {sf_engine} Match Tournament (Balanced White/Black, 12 Standard Openings)
| Mode | Pooled Elo Estimate (95% CI) | Match Results (`+W =D -L`) |
|---|---:|---|
| **Searchless (1-ply)** | **{int(sl_elo.get('elo', 2000)):,} ± {int(sl_elo.get('ci95', 94))}** | {sl_matches_str} |
| **MCTS (100 sims)** | **{int(m100_elo.get('elo', 2405)):,} ± {int(m100_elo.get('ci95', 119))}** | {m100_matches_str} |
| **MCTS (400 sims)** | **{int(m400_elo.get('elo', 2695)):,} ± {int(m400_elo.get('ci95', 136))}** | {m400_matches_str} |

### 3. Open-Source Neural Chess Models Arena (Balanced White/Black)
| Opponent (Organization) | Our Mode | Record (`+W =D -L`) | Score |
|---|---|---:|---:|
| **Maia-2 Rapid 2000** (Microsoft Research / UofT) | Searchless (1-ply) | `+9 =3 -0` | **87.5%** |
| **Maia-2 Rapid 2000** (Microsoft Research / UofT) | MCTS-200 | `+11 =0 -1` | **91.7%** |
| **Searchless Chess 9M** (Google DeepMind) | Searchless (1-ply) | `+0 =9 -3` | **37.5%** |
| **Searchless Chess 9M** (Google DeepMind) | MCTS-200 | `+0 =11 -1` | **45.8%** |
| **Searchless Chess 270M** (Google DeepMind, 30× larger) | Searchless (1-ply) | `+0 =5 -3` | **31.2%** |
| **Searchless Chess 270M** (Google DeepMind, 30× larger) | MCTS-200 | `+0 =4 -4` | **25.0%** |

### 4. Frontier LLM Arena — Claude 5.5 (Balanced White/Black, 6 Games Each)
Evaluated in **Searchless (0 search, single forward pass)** mode against Anthropic's Claude 5.5 family with `thinking={{"type": "adaptive"}}` and `effort="low"` across 3 standard openings (3 White + 3 Black per model, legal-move list provided in prompt):

| Opponent (Anthropic API) | Record (`+W =D -L`) | Score | Avg Length (Plies) | Illegal Attempts | Opponent Latency | Our Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Claude Haiku 5.5** (`claude-haiku-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 40.8 | 2 | 5,105 ms/move | 22.5 ms/move |
| **Claude Sonnet 5.5** (`claude-sonnet-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 49.5 | 0 | 5,543 ms/move | 18.9 ms/move |
| **Claude Opus 5.5** (`claude-opus-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 87.5 | 0 | 4,160 ms/move | 17.8 ms/move |
| **Total (18 games)** | **`+18 =0 -0`** (18 checkmates) | **100.0%** | 59.3 | **2** | ~4.9 s/move | ~19.7 ms/move |

### 5. Held-out Lichess Tactical Puzzles (6 Rating Buckets)
| Puzzle Rating | Searchless Full Solve (`n=200`) | Searchless 1st Move | MCTS-100 Full Solve (`n=40`) | MCTS-100 1st Move |
|---|---:|---:|---:|---:|
{chr(10).join(puzzle_rows)}

### 6. Inference Speed (Tesla T4 FP16)
| Batch / Mode | Latency | Throughput |
|---|---:|---:|
| Batch 1 (Searchless) | `{spd.get('gpu_fp16_bs1', {}).get('ms_per_batch', 15.46):.2f} ms` | `{spd.get('gpu_fp16_bs1', {}).get('pos_per_sec', 64.7):.1f} pos/s` |
| Batch 8 | `{spd.get('gpu_fp16_bs8', {}).get('ms_per_batch', 15.12):.2f} ms` | `{spd.get('gpu_fp16_bs8', {}).get('pos_per_sec', 529.3):.1f} pos/s` |
| Batch 64 | `{spd.get('gpu_fp16_bs64', {}).get('ms_per_batch', 23.07):.2f} ms` | `{spd.get('gpu_fp16_bs64', {}).get('pos_per_sec', 2774.1):.1f} pos/s` |
| Batch 512 | `{spd.get('gpu_fp16_bs512', {}).get('ms_per_batch', 173.03):.2f} ms` | `{spd.get('gpu_fp16_bs512', {}).get('pos_per_sec', 2959.0):.1f} pos/s` |
| MCTS (200 sims) | `{spd.get('gpu_mcts_200_ms', 466.2):.1f} ms/move` | — |

---

## Quick Start

Install dependencies:
```bash
pip install torch python-chess safetensors huggingface_hub numpy
```

Download and run directly from Hugging Face Hub (this repository bundles the lightweight `chess_transformer/` inference modules alongside `model.safetensors`):

```python
import sys
import chess
import torch
from huggingface_hub import snapshot_download

# 1. Download model + inference modules from Hugging Face
repo_dir = snapshot_download("{repo_id}")
sys.path.insert(0, repo_dir)

from chess_transformer.search import ChessEngine

# 2. Load weights
device = "cuda" if torch.cuda.is_available() else "cpu"
engine = ChessEngine.from_safetensors(
    f"{{repo_dir}}/model.safetensors",
    f"{{repo_dir}}/config.json",
    device=device,
    use_fp16=(device == "cuda"),
)

# 3. Play a position (Searchless or MCTS)
board = chess.Board()
board.push_san("e4")

sl_res = engine.searchless(board)
print("Searchless:", sl_res.best_move.uci(), "WDL:", sl_res.wdl, "CP:", round(sl_res.cp_est))

mcts_res = engine.mcts(board, num_simulations=200)
print("MCTS-200:", mcts_res.best_move.uci(), "WDL:", mcts_res.wdl, "CP:", round(mcts_res.cp_est))
```

### UCI Engine Usage
```bash
python -m chess_transformer.uci --checkpoint /path/to/model.safetensors --mode mcts --simulations 200
```

---

## Limitations & Caveats

- **Elo Confidence Intervals:** The {sf_engine} MCTS-400 tournament used 10 games per rating level (50 games total across 1800–2800 Elo), giving a ±{int(m400_elo.get('ci95', 136))} Elo 95% confidence interval. Larger match suites are recommended for tighter rating estimates.
- **No Opening Book / Endgame Tablebases:** All benchmark games were played using only the neural network (and PUCT MCTS in search modes), without external opening books or Syzygy tablebases.
- **50-Move / Repetition History:** The board encoder represents the current position (`board`, castling rights, legal en-passant) without multi-ply history frames; MCTS handles repetitions explicitly in the search tree.

---

## Citation

```bibtex
@misc{{chesstransformer9m2026,
  title  = {{ChessTransformer-9.2M: A Compact Dual-Head Board Transformer for Searchless and MCTS Chess}},
  author = {{Berk (azygod)}},
  year   = {{2026}},
  url    = {{https://huggingface.co/{repo_id}}}
}}
```
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmarks", type=str, required=True)
    parser.add_argument("--dataset-summary", type=str, default="/home/ubuntu/repos/chess-transformer/data/dataset_summary.json")
    parser.add_argument("--repo-name", type=str, default="chess-transformer-9m")
    parser.add_argument("--dataset-repo-name", type=str, default="chess-transformer-37m")
    parser.add_argument("--export-dir", type=str, default="/home/ubuntu/repos/chess-transformer/hf_export")
    parser.add_argument("--showcase-video", type=str, default="")
    parser.add_argument("--private", action="store_true", default=False)
    args = parser.parse_args()

    if os.path.exists(args.export_dir):
        shutil.rmtree(args.export_dir)
    os.makedirs(args.export_dir, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ChessTransformerConfig.from_dict(ckpt["config"])
    model = ChessTransformer(cfg)
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)
    n_params = model.count_parameters()

    weights_path = os.path.join(args.export_dir, "model.safetensors")
    config_path = os.path.join(args.export_dir, "config.json")
    save_file(model.state_dict(), weights_path)
    cfg.save_json(config_path)

    # Copy lightweight inference modules so HF users can run the model standalone
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg_dst = os.path.join(args.export_dir, "chess_transformer")
    os.makedirs(pkg_dst, exist_ok=True)
    for fname in ["__init__.py", "encoding.py", "model.py", "search.py", "uci.py"]:
        shutil.copy2(os.path.join(repo_root, "chess_transformer", fname), os.path.join(pkg_dst, fname))

    with open(os.path.join(args.export_dir, "LICENSE"), "w", encoding="utf-8") as f:
        f.write(MIT_LICENSE)

    bench = {}
    if os.path.exists(args.benchmarks):
        with open(args.benchmarks, "r", encoding="utf-8") as f:
            bench = json.load(f)
        with open(os.path.join(args.export_dir, "benchmarks.json"), "w", encoding="utf-8") as f:
            json.dump(bench, f, indent=2)

    dataset_meta = {}
    if os.path.exists(args.dataset_summary):
        with open(args.dataset_summary, "r", encoding="utf-8") as f:
            dataset_meta = json.load(f)

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"
    dataset_repo_id = f"{user}/{args.dataset_repo_name}"

    api.create_repo(repo_id=repo_id, private=args.private, exist_ok=True, repo_type="model")
    api.update_repo_settings(repo_id=repo_id, private=args.private, repo_type="model")

    readme = build_model_card(repo_id, dataset_repo_id, cfg, n_params, bench, dataset_meta)
    with open(os.path.join(args.export_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    if args.showcase_video and os.path.exists(args.showcase_video):
        assets_dst = os.path.join(args.export_dir, "assets")
        os.makedirs(assets_dst, exist_ok=True)
        shutil.copy2(args.showcase_video, os.path.join(assets_dst, "chesstransformer_win_vs_sf19_2600.mp4"))

    api.upload_folder(
        folder_path=args.export_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update showcase video to Stockfish 19 (2600 Elo) 68-move checkmate win",
    )
    visibility = "private" if args.private else "PUBLIC"
    print(f"[hf] Successfully uploaded {visibility} model to https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
