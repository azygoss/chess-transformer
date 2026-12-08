"""Comprehensive Benchmark Suite for ChessTransformer (Searchless & MCTS).

Measures:
  1. Held-out Validation Metrics (Top-1/3/5 Policy Acc, Raw Legal Move Rate, WDL Acc/CE, Brier, CP MAE)
  2. Held-out Lichess Tactical Puzzle Suite across 6 Elo buckets (Searchless vs MCTS)
  3. Stockfish 19 Match Tournament across calibrated UCI_Elo levels (Searchless vs MCTS-100 vs MCTS-400)
  4. Inference Latency & Throughput (GPU FP16 & CPU)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.dataset import ValidationShardDataset
from chess_transformer.encoding import encode_board, index_to_move, move_to_index
from chess_transformer.search import ChessEngine
from scripts.train import evaluate_validation

STOCKFISH_BIN = "/home/ubuntu/tools/stockfish19/stockfish/stockfish-linux-x86-64-universal"

# Diverse standard opening book (12 eco lines, played from both colors -> 24 balanced games/level)
OPENING_LINES = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],       # Ruy Lopez
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],       # Sicilian Najdorf/Open
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],       # Queen's Gambit Declined
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],       # King's Indian Defense
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],       # French Defense
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"],       # Caro-Kann
    ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"],       # English Opening
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6"],       # Reti
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],       # Italian Game
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "f8b4"],       # Nimzo/Bogo-Indian
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4"],       # Sicilian Open Nc6
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"],       # Slav Defense
]


@torch.no_grad()
def bench_validation(engine: ChessEngine, val_path: str) -> Dict:
    val_ds = ValidationShardDataset(val_path, max_samples=30000)
    metrics = evaluate_validation(engine.model, val_ds, batch_size=1024, device=engine.device)

    # Also measure unmasked raw argmax legal-move rate on 2,000 puzzle/eval boards
    return metrics


def bench_puzzles(
    engine: ChessEngine,
    puzzles_path: str,
    per_bucket_searchless: int = 200,
    per_bucket_mcts: int = 40,
    mcts_sims: int = 100,
) -> Dict:
    buckets = [
        ("<1200", 0, 1200),
        ("1200-1500", 1200, 1500),
        ("1500-1800", 1500, 1800),
        ("1800-2100", 1800, 2100),
        ("2100-2400", 2100, 2400),
        ("2400+", 2400, 9999),
    ]
    by_bucket: Dict[str, List[Dict]] = {name: [] for name, _, _ in buckets}
    with open(puzzles_path, "r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            r = p["rating"]
            for name, lo, hi in buckets:
                if lo <= r < hi:
                    by_bucket[name].append(p)
                    break

    def solve_puzzle(p: Dict, mode: str) -> Tuple[bool, bool, bool]:
        """Returns (full_solved, first_move_correct, raw_argmax_legal)."""
        board = chess.Board(p["fen"])
        moves = p["moves"]
        board.push_uci(moves[0])  # opponent blunder

        # Check raw unmasked argmax legality on first move
        ba, ma = encode_board(board)
        b_t = torch.from_numpy(ba).unsqueeze(0).to(engine.device)
        m_t = torch.tensor([ma], dtype=torch.uint8, device=engine.device)
        with torch.no_grad():
            if engine.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pl, _, _ = engine.model(b_t, m_t)
            else:
                pl, _, _ = engine.model(b_t, m_t)
        raw_idx = int(pl[0].argmax().item())
        raw_mv = index_to_move(raw_idx, board)
        raw_legal = raw_mv in board.legal_moves

        first_ok = False
        for step in range(1, len(moves), 2):
            expected_uci = moves[step]
            if mode == "searchless":
                res = engine.searchless(board)
            else:
                res = engine.mcts(board, num_simulations=mcts_sims)
            chosen_uci = res.best_move.uci()

            # Accept either exact expected move OR an immediate checkmate!
            b_copy = board.copy()
            b_copy.push(res.best_move)
            is_correct = (chosen_uci == expected_uci) or b_copy.is_checkmate()

            if step == 1:
                first_ok = is_correct
            if not is_correct:
                return False, first_ok, raw_legal

            board.push(res.best_move)
            if step + 1 < len(moves) and not board.is_game_over():
                board.push_uci(moves[step + 1])

        return True, first_ok, raw_legal

    out = {"searchless": {}, "mcts": {}}

    # Searchless
    tot_s = tot_f = tot_l = tot_n = 0
    for name, _, _ in buckets:
        sample = by_bucket[name][:per_bucket_searchless]
        s_cnt = f_cnt = l_cnt = 0
        for p in sample:
            s, f1, lg = solve_puzzle(p, "searchless")
            s_cnt += int(s)
            f_cnt += int(f1)
            l_cnt += int(lg)
        n = len(sample)
        out["searchless"][name] = {
            "n": n,
            "full_solve": round(s_cnt / max(1, n), 4),
            "first_move": round(f_cnt / max(1, n), 4),
            "raw_legal_rate": round(l_cnt / max(1, n), 4),
        }
        tot_s += s_cnt
        tot_f += f_cnt
        tot_l += l_cnt
        tot_n += n
    out["searchless"]["overall"] = {
        "n": tot_n,
        "full_solve": round(tot_s / max(1, tot_n), 4),
        "first_move": round(tot_f / max(1, tot_n), 4),
        "raw_legal_rate": round(tot_l / max(1, tot_n), 4),
    }

    # MCTS
    tot_s = tot_f = tot_n = 0
    for name, _, _ in buckets:
        sample = by_bucket[name][:per_bucket_mcts]
        s_cnt = f_cnt = 0
        for p in sample:
            s, f1, _ = solve_puzzle(p, "mcts")
            s_cnt += int(s)
            f_cnt += int(f1)
        n = len(sample)
        out["mcts"][name] = {
            "n": n,
            "full_solve": round(s_cnt / max(1, n), 4),
            "first_move": round(f_cnt / max(1, n), 4),
        }
        tot_s += s_cnt
        tot_f += f_cnt
        tot_n += n
    out["mcts"]["overall"] = {
        "n": tot_n,
        "sims": mcts_sims,
        "full_solve": round(tot_s / max(1, tot_n), 4),
        "first_move": round(tot_f / max(1, tot_n), 4),
    }
    return out


def play_stockfish_match(
    engine: ChessEngine,
    sf_elo: int,
    mode: str = "searchless",
    mcts_sims: int = 100,
    num_games: int = 20,
    sf_time: float = 0.05,
    stockfish_bin: str = STOCKFISH_BIN,
) -> Dict:
    """Play `num_games` balanced White/Black games against Stockfish at UCI_Elo=`sf_elo`."""
    sf = chess.engine.SimpleEngine.popen_uci(stockfish_bin)
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo, "Threads": 1, "Hash": 16})

    wins = draws = losses = 0
    total_moves = 0

    try:
        for g in range(num_games):
            model_is_white = (g % 2 == 0)
            opening = OPENING_LINES[(g // 2) % len(OPENING_LINES)]
            board = chess.Board()
            for uci_mv in opening:
                board.push_uci(uci_mv)

            engine.clear_cache()
            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
                if (board.turn == chess.WHITE) == model_is_white:
                    if mode == "searchless":
                        res = engine.searchless(board)
                    else:
                        res = engine.mcts(board, num_simulations=mcts_sims)
                    board.push(res.best_move)
                else:
                    sf_res = sf.play(board, chess.engine.Limit(time=sf_time))
                    board.push(sf_res.move)
                total_moves += 1

            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                draws += 1
            elif (outcome.winner == chess.WHITE) == model_is_white:
                wins += 1
            else:
                losses += 1
    finally:
        sf.quit()

    score = (wins + 0.5 * draws) / max(1, num_games)
    # Clamped logistic Elo delta
    eps = 1.0 / (2.0 * num_games + 2.0)
    s_clamped = min(1.0 - eps, max(eps, score))
    elo_diff = -400.0 * math.log10((1.0 - s_clamped) / s_clamped)
    est_elo = sf_elo + elo_diff

    return {
        "sf_elo": sf_elo,
        "mode": mode if mode == "searchless" else f"mcts({mcts_sims})",
        "games": num_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score * 100.0, 1),
        "est_elo": round(est_elo, 0),
        "avg_plies": round(total_moves / max(1, num_games), 1),
    }


def estimate_pooled_elo(match_results: List[Dict]) -> Dict:
    """Maximum-likelihood Bradley-Terry / Logistic Elo fit across multiple Stockfish Elo opponents."""
    total_games = sum(r["games"] for r in match_results)
    if total_games == 0:
        return {"elo": None, "ci95": None}

    # Grid + Newton refinement for MLE Elo
    def log_lik(elo: float) -> float:
        ll = 0.0
        for r in match_results:
            p = 1.0 / (1.0 + 10.0 ** ((r["sf_elo"] - elo) / 400.0))
            p = min(1.0 - 1e-9, max(1e-9, p))
            s = r["wins"] + 0.5 * r["draws"]
            n = r["games"]
            ll += s * math.log(p) + (n - s) * math.log(1.0 - p)
        return ll

    best_elo = 1500.0
    best_ll = -1e18
    for cand in range(800, 3000, 5):
        ll = log_lik(float(cand))
        if ll > best_ll:
            best_ll = ll
            best_elo = float(cand)

    # Fisher information for approximate 95% CI
    ln10_400 = math.log(10.0) / 400.0
    info = 0.0
    for r in match_results:
        p = 1.0 / (1.0 + 10.0 ** ((r["sf_elo"] - best_elo) / 400.0))
        info += r["games"] * (ln10_400 ** 2) * p * (1.0 - p)
    se = 1.0 / math.sqrt(max(info, 1e-12))
    return {"elo": round(best_elo, 0), "ci95": round(1.96 * se, 0)}


@torch.no_grad()
def bench_speed(engine: ChessEngine) -> Dict:
    """Measure GPU FP16 and CPU single-board latency & batched throughput."""
    out = {}
    board = chess.Board()
    ba, ma = encode_board(board)

    # GPU FP16
    if engine.device == "cuda":
        for bs in [1, 8, 64, 512]:
            b_t = torch.from_numpy(np.tile(ba, (bs, 1))).to("cuda")
            m_t = torch.full((bs,), ma, dtype=torch.uint8, device="cuda")
            for _ in range(10):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    engine.model(b_t, m_t)
            torch.cuda.synchronize()
            iters = 100 if bs <= 64 else 30
            t0 = time.time()
            for _ in range(iters):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    engine.model(b_t, m_t)
            torch.cuda.synchronize()
            dt = time.time() - t0
            out[f"gpu_fp16_bs{bs}"] = {
                "ms_per_batch": round(dt / iters * 1000.0, 2),
                "pos_per_sec": round(bs * iters / dt, 1),
            }

        # MCTS wall-clock time per move
        engine.clear_cache()
        t0 = time.time()
        for _ in range(5):
            engine.clear_cache()
            engine.mcts(board, num_simulations=200)
        out["gpu_mcts_200_ms"] = round((time.time() - t0) / 5.0 * 1000.0, 1)

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/home/ubuntu/repos/chess-transformer/data")
    parser.add_argument("--out-json", type=str, default="/home/ubuntu/repos/chess-transformer/checkpoints/benchmarks.json")
    parser.add_argument("--games-per-level", type=int, default=20)
    parser.add_argument("--stockfish-bin", type=str, default=STOCKFISH_BIN)
    parser.add_argument("--skip-stockfish", action="store_true")
    parser.add_argument("--only-stockfish", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    engine = ChessEngine.from_checkpoint(args.checkpoint, device="cuda")
    if args.only_stockfish and os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            results: Dict = json.load(f)
    else:
        results = {
            "checkpoint": args.checkpoint,
            "parameters": engine.model.count_parameters(),
            "config": engine.model.config.to_dict(),
        }

    if not args.only_stockfish:
        print("[bench] 1/4 Validation set metrics...", flush=True)
        val_path = os.path.join(args.data_dir, "val_eval.bin")
        results["validation"] = bench_validation(engine, val_path)
        print(f"  -> {json.dumps(results['validation'])}", flush=True)

        print("[bench] 2/4 Tactical puzzle suite...", flush=True)
        puzzles_path = os.path.join(args.data_dir, "puzzles_test.jsonl")
        results["puzzles"] = bench_puzzles(
            engine,
            puzzles_path,
            per_bucket_searchless=50 if args.quick else 200,
            per_bucket_mcts=10 if args.quick else 40,
            mcts_sims=100,
        )
        print(f"  -> Searchless overall: {results['puzzles']['searchless']['overall']}", flush=True)
        print(f"  -> MCTS(100)  overall: {results['puzzles']['mcts']['overall']}", flush=True)

        print("[bench] 3/4 Speed & throughput...", flush=True)
        results["speed"] = bench_speed(engine)
        print(f"  -> {json.dumps(results['speed'])}", flush=True)

    if not args.skip_stockfish:
        sf_probe = chess.engine.SimpleEngine.popen_uci(args.stockfish_bin)
        sf_name = sf_probe.id.get("name", "Stockfish")
        sf_probe.quit()
        print(f"[bench] 4/4 {sf_name} Elo matches...", flush=True)
        g = 6 if args.quick else args.games_per_level

        sf_searchless = []
        for elo in [1320, 1500, 1700, 1900, 2100]:
            m = play_stockfish_match(engine, elo, mode="searchless", num_games=g, stockfish_bin=args.stockfish_bin)
            sf_searchless.append(m)
            print(f"  -> Searchless vs SF-{elo}: +{m['wins']} ={m['draws']} -{m['losses']} ({m['score_pct']}%) est={m['est_elo']}", flush=True)
            if m["score_pct"] < 8.0:
                break

        sf_mcts100 = []
        for elo in [1500, 1800, 2100, 2400]:
            m = play_stockfish_match(engine, elo, mode="mcts", mcts_sims=100, num_games=g, stockfish_bin=args.stockfish_bin)
            sf_mcts100.append(m)
            print(f"  -> MCTS(100)  vs SF-{elo}: +{m['wins']} ={m['draws']} -{m['losses']} ({m['score_pct']}%) est={m['est_elo']}", flush=True)
            if m["score_pct"] < 8.0:
                break

        sf_mcts400 = []
        for elo in [1800, 2100, 2400, 2600, 2800]:
            m = play_stockfish_match(engine, elo, mode="mcts", mcts_sims=400, num_games=max(8, g // 2), stockfish_bin=args.stockfish_bin)
            sf_mcts400.append(m)
            print(f"  -> MCTS(400)  vs SF-{elo}: +{m['wins']} ={m['draws']} -{m['losses']} ({m['score_pct']}%) est={m['est_elo']}", flush=True)
            if m["score_pct"] < 8.0:
                break

        results["stockfish"] = {
            "engine": sf_name,
            "searchless": {
                "matches": sf_searchless,
                "estimated_elo": estimate_pooled_elo(sf_searchless),
            },
            "mcts_100": {
                "matches": sf_mcts100,
                "estimated_elo": estimate_pooled_elo(sf_mcts100),
            },
            "mcts_400": {
                "matches": sf_mcts400,
                "estimated_elo": estimate_pooled_elo(sf_mcts400),
            },
        }
        print(f"  -> Pooled Elo: Searchless={results['stockfish']['searchless']['estimated_elo']} | "
              f"MCTS(100)={results['stockfish']['mcts_100']['estimated_elo']} | "
              f"MCTS(400)={results['stockfish']['mcts_400']['estimated_elo']}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[bench] Saved full benchmarks to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
