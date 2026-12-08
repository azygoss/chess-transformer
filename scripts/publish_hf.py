"""Export trained ChessTransformer to safetensors + config + model card and upload to private HF repo."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.model import ChessTransformer, ChessTransformerConfig


def build_model_card(
    repo_id: str, cfg: ChessTransformerConfig, n_params: int, bench: dict, dataset_meta: dict
) -> str:
    val = bench.get("validation", {})
    puz = bench.get("puzzles", {})
    sf = bench.get("stockfish", {})
    spd = bench.get("speed", {})

    sl_elo = sf.get("searchless", {}).get("estimated_elo", {})
    m100_elo = sf.get("mcts_100", {}).get("estimated_elo", {})
    m400_elo = sf.get("mcts_400", {}).get("estimated_elo", {})

    lines = [
        "---",
        "license: mit",
        "tags:",
        "  - chess",
        "  - transformer",
        "  - reinforcement-learning",
        "  - mcts",
        "  - searchless-chess",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        f"A **{n_params / 1e6:.2f}M-parameter** dual-head 64-square Board Transformer trained on Stockfish-evaluated Lichess positions and Lichess tactical puzzles, supporting both **Searchless (1-ply)** play and **PUCT MCTS**.",
        "",
        "## Architecture",
        f"- **Parameters:** `{n_params:,}` ({n_params / 1e6:.3f}M)",
        f"- **Backbone:** {cfg.n_layers}-layer Pre-RMSNorm Transformer, `d_model={cfg.d_model}`, `n_heads={cfg.n_heads}`, `d_ff={cfg.d_ff}` (SwiGLU), QK-Norm, 2D RoPE on `(rank, file)`",
        f"- **Policy Head:** LC0 BT4-style Bilinear Attention Policy Head (`d_policy={cfg.d_policy}`) over all `1,858` canonical chess moves",
        f"- **Value Head:** Multi-query (`{cfg.n_value_queries}` queries) Attention-Pooled WDL `[Win, Draw, Loss]` + auxiliary scalar centipawn head",
        "",
        "## Training Data",
        f"- Lichess Stockfish Cloud Evaluations: `{dataset_meta.get('eval_train_positions', 'N/A'):,}` training positions (`{dataset_meta.get('eval_val_positions', 'N/A'):,}` leak-free held-out validation positions)",
        f"- Lichess Tactical Puzzles: `{dataset_meta.get('puzzle_train_positions', 'N/A'):,}` tactical training positions (`{dataset_meta.get('puzzle_test_count', 'N/A'):,}` held-out test puzzles)",
        "",
        "## Benchmarks",
        "",
        "### Held-out Validation Set",
        "| Metric | Value |",
        "|---|---:|",
        f"| Policy Top-1 Accuracy | {val.get('top1', 0)*100:.2f}% |",
        f"| Policy Top-3 Accuracy | {val.get('top3', 0)*100:.2f}% |",
        f"| Policy Top-5 Accuracy | {val.get('top5', 0)*100:.2f}% |",
        f"| Policy Cross-Entropy | {val.get('pol_loss', 0):.4f} |",
        f"| WDL Accuracy | {val.get('wdl_acc', 0)*100:.2f}% |",
        f"| Win-Prob Brier Score | {val.get('win_brier', 0):.4f} |",
        f"| Centipawn MAE (non-mate) | {val.get('cp_mae', 0):.1f} cp |",
        "",
        "### Stockfish 17.1 Elo Estimates",
        "| Mode | Estimated Elo | 95% CI |",
        "|---|---:|---:|",
        f"| Searchless (1-ply) | {sl_elo.get('elo', 'N/A')} | ±{sl_elo.get('ci95', 'N/A')} |",
        f"| MCTS (100 sims) | {m100_elo.get('elo', 'N/A')} | ±{m100_elo.get('ci95', 'N/A')} |",
        f"| MCTS (400 sims) | {m400_elo.get('elo', 'N/A')} | ±{m400_elo.get('ci95', 'N/A')} |",
        "",
        "### Tactical Puzzle Solve Rate (Held-out)",
        f"- Searchless overall: **{puz.get('searchless', {}).get('overall', {}).get('full_solve', 0)*100:.1f}%** full solve / **{puz.get('searchless', {}).get('overall', {}).get('first_move', 0)*100:.1f}%** first move",
        f"- MCTS (100 sims) overall: **{puz.get('mcts', {}).get('overall', {}).get('full_solve', 0)*100:.1f}%** full solve / **{puz.get('mcts', {}).get('overall', {}).get('first_move', 0)*100:.1f}%** first move",
        "",
        "### Inference Throughput (Tesla T4 FP16)",
        f"- Batch 1: `{spd.get('gpu_fp16_bs1', {}).get('ms_per_batch', 'N/A')} ms`",
        f"- Batch 512: `{spd.get('gpu_fp16_bs512', {}).get('pos_per_sec', 'N/A')} pos/s`",
        f"- MCTS 200 sims: `{spd.get('gpu_mcts_200_ms', 'N/A')} ms/move`",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmarks", type=str, required=True)
    parser.add_argument("--dataset-summary", type=str, default="/home/ubuntu/repos/chess-transformer/data/dataset_summary.json")
    parser.add_argument("--repo-name", type=str, default="chess-transformer-9m")
    parser.add_argument("--export-dir", type=str, default="/home/ubuntu/repos/chess-transformer/hf_export")
    parser.add_argument("--private", action="store_true", default=True)
    args = parser.parse_args()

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
    api.create_repo(repo_id=repo_id, private=args.private, exist_ok=True, repo_type="model")

    readme = build_model_card(repo_id, cfg, n_params, bench, dataset_meta)
    with open(os.path.join(args.export_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    api.upload_folder(folder_path=args.export_dir, repo_id=repo_id, repo_type="model")
    print(f"[hf] Successfully uploaded private model to https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
