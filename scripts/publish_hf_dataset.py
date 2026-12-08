"""Publish the 36.94M-position ChessTransformer dataset to Hugging Face Hub (public, CC0-1.0).

Uploads:
  - data/val_eval.parquet        : 30,376 decoded held-out Stockfish eval positions (HF Dataset Viewer ready)
  - data/puzzles_test.parquet    : 4,705 held-out multi-move Lichess tactical puzzles (HF Dataset Viewer ready)
  - shards/train_eval_*.bin      : 31 memory-mapped binary shards (30,007,624 positions, 80 bytes/record)
  - shards/train_puzzle_*.bin    : 7 memory-mapped binary shards (6,933,253 positions, 80 bytes/record)
  - shards/val_eval.bin          : Raw 80-byte binary validation shard (30,376 positions)
  - shards/puzzles_test.jsonl    : Raw JSONL held-out tactical puzzles (4,705 puzzles)
  - dataset_summary.json         : Exact split counts
  - loader.py                    : Standalone Python loader (ShardBatchStream + decode helpers)
  - LICENSE                      : CC0-1.0 Universal
  - README.md                    : Comprehensive Hugging Face Dataset Card
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.dataset import RECORD_DTYPE, load_shard
from chess_transformer.encoding import IDX_TO_MOVE, UNDERPROMO_CHAR

CC0_LICENSE = """Creative Commons Zero v1.0 Universal (CC0 1.0 Public Domain Dedication)

This dataset is derived from the public-domain Lichess Stockfish Cloud Evaluation
database (https://database.lichess.org/#evals) and the public-domain Lichess Puzzle
database (https://database.lichess.org/#puzzles), both released under CC0 1.0.

To the extent possible under law, the creator has waived all copyright and related
or neighboring rights to this processed dataset. You can copy, modify, distribute
and perform the work, even for commercial purposes, all without asking permission.

Full legal code: https://creativecommons.org/publicdomain/zero/1.0/legalcode
"""

PIECE_MAP = {
    1: chess.Piece(chess.PAWN, chess.WHITE),
    2: chess.Piece(chess.KNIGHT, chess.WHITE),
    3: chess.Piece(chess.BISHOP, chess.WHITE),
    4: chess.Piece(chess.ROOK, chess.WHITE),
    5: chess.Piece(chess.QUEEN, chess.WHITE),
    6: chess.Piece(chess.KING, chess.WHITE),
    7: chess.Piece(chess.PAWN, chess.BLACK),
    8: chess.Piece(chess.KNIGHT, chess.BLACK),
    9: chess.Piece(chess.BISHOP, chess.BLACK),
    10: chess.Piece(chess.ROOK, chess.BLACK),
    11: chess.Piece(chess.QUEEN, chess.BLACK),
    12: chess.Piece(chess.KING, chess.BLACK),
}


def decode_record_to_fen(board_arr: np.ndarray, meta: int) -> str:
    board = chess.Board.empty()
    for sq in range(64):
        pid = int(board_arr[sq])
        if pid != 0:
            board.set_piece_at(sq, PIECE_MAP[pid])
    board.turn = chess.WHITE
    castling_mask = 0
    if meta & 1:
        castling_mask |= chess.BB_H1
    if meta & 2:
        castling_mask |= chess.BB_A1
    if meta & 4:
        castling_mask |= chess.BB_H8
    if meta & 8:
        castling_mask |= chess.BB_A8
    board.castling_rights = castling_mask
    ep_code = (meta >> 4) & 0xF
    if 1 <= ep_code <= 8:
        board.ep_square = chess.square(ep_code - 1, 5)
    return board.fen()


def decode_move_idx(idx: int) -> str:
    if idx == 65535 or idx >= len(IDX_TO_MOVE):
        return ""
    f_sq, t_sq, promo = IDX_TO_MOVE[idx]
    uci = chess.square_name(f_sq) + chess.square_name(t_sq)
    if promo is not None:
        uci += UNDERPROMO_CHAR[promo]
    return uci


def export_val_parquet(val_bin_path: str, out_parquet: str) -> int:
    mm = load_shard(val_bin_path)
    n = len(mm)
    fens = []
    best_moves = []
    second_moves = []
    second_weights = []
    depths = []
    wdl_w = []
    wdl_d = []
    wdl_l = []
    cps = []

    for i in range(n):
        rec = mm[i]
        fens.append(decode_record_to_fen(rec["board"], int(rec["meta"])))
        best_moves.append(decode_move_idx(int(rec["move1"])))
        second_moves.append(decode_move_idx(int(rec["move2"])))
        second_weights.append(round(float(rec["move2_w"]) / 255.0, 4))
        depths.append(int(rec["depth"]))
        w = round(float(rec["wdl_w"]) / 255.0, 4)
        d = round(float(rec["wdl_d"]) / 255.0, 4)
        l = round(max(0.0, 1.0 - w - d), 4)
        wdl_w.append(w)
        wdl_d.append(d)
        wdl_l.append(l)
        cps.append(int(rec["cp"]))

    table = pa.table({
        "canonical_fen": pa.array(fens, type=pa.string()),
        "best_move": pa.array(best_moves, type=pa.string()),
        "second_move": pa.array(second_moves, type=pa.string()),
        "second_move_weight": pa.array(second_weights, type=pa.float32()),
        "depth": pa.array(depths, type=pa.uint8()),
        "wdl_win": pa.array(wdl_w, type=pa.float32()),
        "wdl_draw": pa.array(wdl_d, type=pa.float32()),
        "wdl_loss": pa.array(wdl_l, type=pa.float32()),
        "cp": pa.array(cps, type=pa.int16()),
    })
    pq.write_table(table, out_parquet, compression="zstd")
    return n


def export_puzzles_parquet(puzzles_jsonl_path: str, out_parquet: str) -> int:
    ids, fens, moves, ratings, buckets, themes = [], [], [], [], [], []
    with open(puzzles_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            r = int(row["rating"])
            if r < 1200:
                b = "<1200"
            elif r < 1500:
                b = "1200-1500"
            elif r < 1800:
                b = "1500-1800"
            elif r < 2100:
                b = "1800-2100"
            elif r < 2400:
                b = "2100-2400"
            else:
                b = "2400+"
            ids.append(str(row["id"]))
            fens.append(str(row["fen"]))
            moves.append(list(row["moves"]))
            ratings.append(r)
            buckets.append(b)
            themes.append(str(row.get("themes", "")))

    table = pa.table({
        "id": pa.array(ids, type=pa.string()),
        "fen": pa.array(fens, type=pa.string()),
        "moves": pa.array(moves, type=pa.list_(pa.string())),
        "rating": pa.array(ratings, type=pa.int32()),
        "rating_bucket": pa.array(buckets, type=pa.string()),
        "themes": pa.array(themes, type=pa.string()),
    })
    pq.write_table(table, out_parquet, compression="zstd")
    return len(ids)


def build_dataset_card(dataset_repo_id: str, model_repo_id: str, meta: dict) -> str:
    n_eval_train = meta.get("eval_train_positions", 30007624)
    n_eval_val = meta.get("eval_val_positions", 30376)
    n_puz_train = meta.get("puzzle_train_positions", 6933253)
    n_puz_test = meta.get("puzzle_test_count", 4705)
    n_train_total = n_eval_train + n_puz_train

    return f"""---
license: cc0-1.0
task_categories:
  - reinforcement-learning
  - tabular-classification
  - tabular-regression
tags:
  - chess
  - stockfish
  - lichess
  - searchless-chess
  - mcts
  - policy-value
  - board-games
size_categories:
  - 10M<n<100M
configs:
  - config_name: val_eval
    default: true
    data_files:
      - split: validation
        path: data/val_eval.parquet
  - config_name: puzzles_test
    data_files:
      - split: test
        path: data/puzzles_test.parquet
---

# ChessTransformer-37M Dataset (`{dataset_repo_id}`)

A curated, leak-free, GPU-ready chess training and evaluation dataset containing **{n_train_total:,} training positions** plus **{n_eval_val:,} held-out Stockfish evaluation positions** and **{n_puz_test:,} held-out multi-move tactical puzzles** across 6 Elo buckets.

Built from public-domain Lichess databases and used to train **[`{model_repo_id}`](https://huggingface.co/{model_repo_id})** (9.24M-parameter Board Transformer, ~2,000 Elo Searchless / ~2,695 Elo MCTS-400 vs. Stockfish 19).

- **Training & Evaluation Code (GitHub):** [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer)
- **Pretrained Model Weights (Hugging Face, MIT):** [{model_repo_id}](https://huggingface.co/{model_repo_id})

---

## Dataset Splits & Files

| Split / File | Records | Format | Description |
|---|---:|---|---|
| `shards/train_eval_0000..0030.bin` | `{n_eval_train:,}` | 80-byte binary memmap (31 shards, 2.3 GB) | Lichess Stockfish cloud evaluations with PV1/PV2 moves, depth, WDL, and centipawns |
| `shards/train_puzzle_0000..0006.bin` | `{n_puz_train:,}` | 80-byte binary memmap (7 shards, 534 MB) | Lichess tactical puzzle positions (every player move in winning tactical lines) |
| `shards/val_eval.bin` & `data/val_eval.parquet` | `{n_eval_val:,}` | Binary + Parquet (Viewer-ready) | Leak-free held-out Stockfish validation positions |
| `shards/puzzles_test.jsonl` & `data/puzzles_test.parquet` | `{n_puz_test:,}` | JSONL + Parquet (Viewer-ready) | Leak-free held-out Lichess tactical puzzles stratified across 6 rating buckets (`<1200` to `2400+`) |

**Total size on disk:** ~2.8 GB (ultra-compact 80 bytes per training position, zero JSON/FEN parsing overhead during GPU training).

### Held-out Puzzle Distribution (`puzzles_test`)
- `< 1200`: 1,000 puzzles
- `1200–1500`: 1,000 puzzles
- `1500–1800`: 1,000 puzzles
- `1800–2100`: 804 puzzles
- `2100–2400`: 550 puzzles
- `2400+`: 351 puzzles

---

## Binary Shard Schema (80 Bytes / Record)

Every training/validation position is canonicalized to the **side-to-move's perspective** (as if White to move; when Black is to move, ranks are mirrored `r -> 7 - r`, piece colors & castling rights are swapped, en-passant is mirrored, moves are vertically mirrored, and CP/WDL are negated).

| Field | Dtype | Bytes | Description |
|---|---|---:|---|
| `board` | `uint8[64]` | 64 | Square tokens (`sq = rank*8 + file`, `a1=0..h8=63`). `0`=empty, `1..6`=our `P,N,B,R,Q,K`, `7..12`=opp `P,N,B,R,Q,K` |
| `meta` | `uint8` | 1 | Bits `0..3`: castling rights (`WK, WQ, BK, BQ`); Bits `4..7`: legal en-passant file `1..8` (`0` if none) |
| `source` | `uint8` | 1 | `0` = Lichess Stockfish eval, `1` = Lichess tactical puzzle |
| `move1` | `uint16` | 2 | Best canonical move index in `[0..1857]` (LC0/AlphaZero 1,858-move geometry) |
| `move2` | `uint16` | 2 | 2nd PV move index (`65535` if unavailable) |
| `move2_w` | `uint8` | 1 | Soft-target weight for `move2` (`value / 255.0`) |
| `depth` | `uint8` | 1 | Stockfish search depth (`0..255`), enabling high-depth annealing (e.g., `depth >= 24`) |
| `wdl_w` | `uint8` | 1 | Win probability (`value / 255.0`) |
| `wdl_d` | `uint8` | 1 | Draw probability (`value / 255.0`; Loss = `1 - W - D`) |
| `cp` | `int16` | 2 | Clamped centipawn score in `[-10000, +10000]` |
| `pad` | `uint8[4]` | 4 | Alignment padding (total = 80 bytes) |

---

## Usage

### 1. Inspect Held-out Validation & Tactical Puzzles via `datasets`
```python
from datasets import load_dataset

# Held-out Stockfish validation positions (30,376 rows)
val_ds = load_dataset("{dataset_repo_id}", "val_eval", split="validation")
print(val_ds[0])

# Held-out tactical puzzles across 6 Elo buckets (4,705 puzzles)
puz_ds = load_dataset("{dataset_repo_id}", "puzzles_test", split="test")
print(puz_ds[0])
```

### 2. High-Throughput Training on All 36.94M Positions (Memory-Mapped Shards)
```python
import glob
from huggingface_hub import snapshot_download
import numpy as np

# Download binary shards (~2.8 GB total)
data_dir = snapshot_download(
    repo_id="{dataset_repo_id}",
    repo_type="dataset",
    allow_patterns=["shards/*", "loader.py"],
)

# Zero-copy memory-mapped access via NumPy
RECORD_DTYPE = np.dtype([
    ("board", np.uint8, (64,)), ("meta", np.uint8), ("source", np.uint8),
    ("move1", np.uint16), ("move2", np.uint16), ("move2_w", np.uint8),
    ("depth", np.uint8), ("wdl_w", np.uint8), ("wdl_d", np.uint8),
    ("cp", np.int16), ("pad", np.uint8, (4,)),
])

shard_paths = sorted(glob.glob(f"{{data_dir}}/shards/train_*.bin"))
mm = np.memmap(shard_paths[0], dtype=RECORD_DTYPE, mode="r")
print(f"Loaded {{len(mm):,}} positions from {{shard_paths[0]}}")
```

Or use the bundled `loader.py` (`ShardBatchStream`) directly with a PyTorch `DataLoader` for 200k+ pos/s CPU feeding speed.

---

## Data Sources & License

All positions are derived from public-domain Lichess databases:
- [Lichess Stockfish Cloud Evaluations](https://database.lichess.org/#evals) (`lichess_db_eval.jsonl.zst`, CC0 1.0)
- [Lichess Tactical Puzzles](https://database.lichess.org/#puzzles) (`lichess_db_puzzle.csv.zst`, CC0 1.0)

Released under **CC0 1.0 Universal (Public Domain)**.

## Citation

```bibtex
@misc{{chesstransformer37m2026,
  title  = {{ChessTransformer-37M: Compact Memory-Mapped Chess Evaluation and Tactical Puzzle Dataset}},
  author = {{Berk (azygod)}},
  year   = {{2026}},
  url    = {{https://huggingface.co/datasets/{dataset_repo_id}}}
}}
```
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/home/ubuntu/repos/chess-transformer/data")
    parser.add_argument("--dataset-repo-name", type=str, default="chess-transformer-37m")
    parser.add_argument("--model-repo-name", type=str, default="chess-transformer-9m")
    parser.add_argument("--staging-dir", type=str, default="/home/ubuntu/repos/chess-transformer/hf_dataset_export")
    args = parser.parse_args()

    if os.path.exists(args.staging_dir):
        shutil.rmtree(args.staging_dir)
    os.makedirs(os.path.join(args.staging_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(args.staging_dir, "shards"), exist_ok=True)

    print("[dataset] Exporting Parquet viewer splits...", flush=True)
    n_val = export_val_parquet(
        os.path.join(args.data_dir, "val_eval.bin"),
        os.path.join(args.staging_dir, "data", "val_eval.parquet"),
    )
    n_puz = export_puzzles_parquet(
        os.path.join(args.data_dir, "puzzles_test.jsonl"),
        os.path.join(args.staging_dir, "data", "puzzles_test.parquet"),
    )
    print(f"[dataset] Exported val_eval.parquet ({n_val:,} rows) and puzzles_test.parquet ({n_puz:,} rows)", flush=True)

    # Hardlink all binary shards & jsonl into staging/shards (zero extra disk copy!)
    for fname in sorted(os.listdir(args.data_dir)):
        src = os.path.join(args.data_dir, fname)
        if fname.endswith(".bin") or fname.endswith(".jsonl"):
            os.link(src, os.path.join(args.staging_dir, "shards", fname))
        elif fname == "dataset_summary.json":
            shutil.copy2(src, os.path.join(args.staging_dir, fname))

    # Include standalone loader.py
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    shutil.copy2(
        os.path.join(repo_root, "chess_transformer", "dataset.py"),
        os.path.join(args.staging_dir, "loader.py"),
    )

    with open(os.path.join(args.staging_dir, "LICENSE"), "w", encoding="utf-8") as f:
        f.write(CC0_LICENSE)

    with open(os.path.join(args.data_dir, "dataset_summary.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    api = HfApi()
    user = api.whoami()["name"]
    dataset_repo_id = f"{user}/{args.dataset_repo_name}"
    model_repo_id = f"{user}/{args.model_repo_name}"

    readme = build_dataset_card(dataset_repo_id, model_repo_id, meta)
    with open(os.path.join(args.staging_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    api.create_repo(repo_id=dataset_repo_id, private=False, exist_ok=True, repo_type="dataset")
    api.update_repo_settings(repo_id=dataset_repo_id, private=False, repo_type="dataset")

    print(f"[dataset] Uploading ~2.8 GB dataset to https://huggingface.co/datasets/{dataset_repo_id} ...", flush=True)
    api.upload_folder(
        folder_path=args.staging_dir,
        repo_id=dataset_repo_id,
        repo_type="dataset",
        commit_message="Open-source release: 36.94M training shards, held-out Parquet/JSONL splits, loader, CC0-1.0 license, and Dataset Card",
    )
    print(f"[dataset] Successfully published PUBLIC dataset to https://huggingface.co/datasets/{dataset_repo_id}", flush=True)


if __name__ == "__main__":
    main()
