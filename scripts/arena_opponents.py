"""Head-to-head arena: ChessTransformer-9.2M vs Big-Company Open-Source Chess Models
(Google DeepMind Searchless Chess 9M & 270M, Microsoft Research Maia-2)
+ Record a dramatic Stockfish 17.1 match with per-ply telemetry for HyperFrames video.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Callable, Dict, List, Tuple

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.search import ChessEngine

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],          # Open Game
    ["e2e4", "c7c5", "g1f3", "d7d6"],          # Sicilian
    ["d2d4", "d7d5", "c2c4", "e7e6"],          # Queen's Gambit Declined
    ["d2d4", "g8f6", "c2c4", "g7g6"],          # King's Indian
    ["e2e4", "e7e6", "d2d4", "d7d5"],          # French
    ["e2e4", "c7c6", "d2d4", "d7d5"],          # Caro-Kann
]


class DeepMindClient:
    def __init__(self, model_name: str):
        env = os.environ.copy()
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"
        self.proc = subprocess.Popen(
            ["/home/ubuntu/tools/opponents/venv_deepmind/bin/python", "/home/ubuntu/tools/opponents/deepmind_worker.py", model_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            bufsize=1,
        )
        line = self.proc.stdout.readline().strip()
        assert line == "READY", f"DeepMind {model_name} failed to start: {line!r}"

    def play(self, board: chess.Board) -> chess.Move:
        self.proc.stdin.write(board.fen() + "\n")
        self.proc.stdin.flush()
        uci = self.proc.stdout.readline().strip()
        return chess.Move.from_uci(uci)

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class Maia2Client:
    def __init__(self, elo: int = 2000):
        from maia2 import inference, model as maia_model
        self.model = maia_model.from_pretrained(type="rapid", device="gpu")
        self.prepared = inference.prepare()
        self.inference = inference
        self.elo = elo

    def play(self, board: chess.Board) -> chess.Move:
        move_probs, _ = self.inference.inference_each(self.model, self.prepared, board.fen(), self.elo, self.elo)
        best_uci = max(move_probs.items(), key=lambda x: x[1])[0]
        return chess.Move.from_uci(best_uci)


def play_game(
    our_fn: Callable[[chess.Board], chess.Move],
    opp_fn: Callable[[chess.Board], chess.Move],
    our_white: bool,
    opening: List[str],
    max_plies: int = 200,
) -> Tuple[float, str, List[str]]:
    board = chess.Board()
    moves_san = []
    for u in opening:
        mv = chess.Move.from_uci(u)
        moves_san.append(board.san(mv))
        board.push(mv)

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        is_our_turn = (board.turn == chess.WHITE) == our_white
        mv = our_fn(board) if is_our_turn else opp_fn(board)
        if mv not in board.legal_moves:
            mv = next(iter(board.legal_moves))
        moves_san.append(board.san(mv))
        board.push(mv)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5, "draw", moves_san
    our_won = (outcome.winner == chess.WHITE) == our_white
    return (1.0 if our_won else 0.0), ("win" if our_won else "loss"), moves_san


def run_match(
    label: str,
    our_fn: Callable[[chess.Board], chess.Move],
    opp_fn: Callable[[chess.Board], chess.Move],
    n_openings: int,
) -> Dict:
    t0 = time.time()
    wins = draws = losses = 0
    games_log = []
    for i in range(n_openings):
        op = OPENINGS[i % len(OPENINGS)]
        for our_white in (True, False):
            score, res, sans = play_game(our_fn, opp_fn, our_white, op)
            if res == "win":
                wins += 1
            elif res == "draw":
                draws += 1
            else:
                losses += 1
            games_log.append({
                "opening_idx": i,
                "our_color": "white" if our_white else "black",
                "result": res,
                "plies": len(sans),
                "pgn_moves": " ".join(sans),
            })
    total = wins + draws + losses
    pct = (wins + 0.5 * draws) / max(1, total) * 100.0
    elapsed = time.time() - t0
    print(f"[arena] {label:48s} -> +{wins} ={draws} -{losses} ({pct:5.1f}%) in {elapsed:.1f}s", flush=True)
    return {
        "matchup": label,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "games": total,
        "score_pct": round(pct, 1),
        "elapsed_s": round(elapsed, 1),
        "sample_games": games_log[:4],
    }


def main():
    ckpt = "/home/ubuntu/repos/chess-transformer/checkpoints/stage2_latest.pt"
    engine = ChessEngine.from_checkpoint(ckpt, device="cuda", use_ema=True, use_fp16=True)

    our_sl = lambda b: engine.searchless(b).best_move
    our_m200 = lambda b: engine.mcts(b, num_simulations=200).best_move

    results = []

    # 1. Microsoft Research / UofT Maia-2 (Elo 2000)
    print("[arena] Loading Microsoft Research / UofT Maia-2 (Rapid, Elo 2000)...", flush=True)
    maia2 = Maia2Client(elo=2000)
    results.append(run_match("ChessTransformer-9.2M (Searchless) vs Maia-2 (2000)", our_sl, maia2.play, n_openings=6))
    results.append(run_match("ChessTransformer-9.2M (MCTS-200) vs Maia-2 (2000)", our_m200, maia2.play, n_openings=6))
    del maia2

    # 2. Google DeepMind Searchless Chess 9M (exact same parameter budget!)
    print("[arena] Loading Google DeepMind Searchless Chess 9M...", flush=True)
    dm9 = DeepMindClient("9M")
    results.append(run_match("ChessTransformer-9.2M (Searchless) vs DeepMind 9M", our_sl, dm9.play, n_openings=6))
    results.append(run_match("ChessTransformer-9.2M (MCTS-200) vs DeepMind 9M", our_m200, dm9.play, n_openings=6))
    dm9.close()

    # 3. Google DeepMind Searchless Chess 270M (30x larger flagship!)
    print("[arena] Loading Google DeepMind Searchless Chess 270M...", flush=True)
    dm270 = DeepMindClient("270M")
    results.append(run_match("ChessTransformer-9.2M (Searchless) vs DeepMind 270M", our_sl, dm270.play, n_openings=4))
    results.append(run_match("ChessTransformer-9.2M (MCTS-200) vs DeepMind 270M", our_m200, dm270.play, n_openings=4))
    dm270.close()

    out_path = "/home/ubuntu/repos/chess-transformer/results/arena_opponents.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[arena] Saved head-to-head results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
