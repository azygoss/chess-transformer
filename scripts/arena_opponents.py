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


def record_stockfish_showcase_game(engine: ChessEngine, sf_path: str, sf_elo: int = 2400, sims: int = 400) -> Dict:
    """Play up to 6 games vs Stockfish 17.1 and return the cleanest, sharpest ChessTransformer win with full telemetry."""
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo, "Threads": 2, "Hash": 64})

    best_game = None
    openings = [
        ["e2e4", "c7c5"],        # Sicilian
        ["e2e4", "e7e5"],        # Open Game
        ["d2d4", "g8f6"],        # Indian
        ["d2d4", "d7d5"],        # Queen's Gambit
    ]

    try:
        for idx, op in enumerate(openings):
            board = chess.Board()
            engine.clear_cache()
            frames = [{
                "ply": 0,
                "fen": board.fen(),
                "san": "",
                "uci": "",
                "mover": "",
                "wdl_white": [0.29, 0.46, 0.25],
                "cp_white": 20,
                "comment": "Starting Position",
            }]
            for u in op:
                mv = chess.Move.from_uci(u)
                san = board.san(mv)
                board.push(mv)
                res_eval = engine.searchless(board)
                w, d, l = res_eval.wdl
                if board.turn == chess.BLACK:
                    wdl_w = [round(l, 3), round(d, 3), round(w, 3)]
                    cp_w = round(-res_eval.cp_est)
                else:
                    wdl_w = [round(w, 3), round(d, 3), round(l, 3)]
                    cp_w = round(res_eval.cp_est)
                frames.append({
                    "ply": board.ply(),
                    "fen": board.fen(),
                    "san": san,
                    "uci": mv.uci(),
                    "mover": "ChessTransformer" if board.turn == chess.BLACK else f"Stockfish {sf_elo}",
                    "wdl_white": wdl_w,
                    "cp_white": cp_w,
                    "is_capture": False,
                    "is_check": board.is_check(),
                })

            while not board.is_game_over(claim_draw=True) and board.ply() < 140:
                if board.turn == chess.WHITE:
                    res = engine.mcts(board, num_simulations=sims)
                    mv = res.best_move
                    w, d, l = res.wdl
                    wdl_w = [round(w, 3), round(d, 3), round(l, 3)]
                    cp_w = round(res.cp_est)
                    mover = "ChessTransformer"
                else:
                    sf_res = sf.play(board, chess.engine.Limit(time=0.05))
                    mv = sf_res.move
                    mover = f"Stockfish {sf_elo}"
                    wdl_w = None
                    cp_w = None

                is_cap = board.is_capture(mv)
                san = board.san(mv)
                board.push(mv)

                if wdl_w is None:
                    ev = engine.searchless(board)
                    w, d, l = ev.wdl
                    wdl_w = [round(w, 3), round(d, 3), round(l, 3)]
                    cp_w = round(ev.cp_est)

                frames.append({
                    "ply": board.ply(),
                    "fen": board.fen(),
                    "san": san,
                    "uci": mv.uci(),
                    "mover": mover,
                    "wdl_white": wdl_w,
                    "cp_white": cp_w,
                    "is_capture": is_cap,
                    "is_check": board.is_check(),
                })

            outcome = board.outcome(claim_draw=True)
            if outcome and outcome.winner == chess.WHITE:
                term = outcome.termination.name
                game_obj = {
                    "white": "ChessTransformer-9.2M (MCTS-400)",
                    "black": f"Stockfish 17.1 ({sf_elo} Elo)",
                    "result": "1-0",
                    "termination": term,
                    "total_plies": board.ply(),
                    "frames": frames,
                }
                print(f"[showcase] Found clean WIN vs Stockfish {sf_elo}: {board.ply()} plies ({term})!", flush=True)
                # Prefer a sharp checkmate under 100 plies
                if best_game is None or (term == "CHECKMATE" and board.ply() < best_game["total_plies"]):
                    best_game = game_obj
                if term == "CHECKMATE" and board.ply() <= 90:
                    break
    finally:
        sf.quit()

    return best_game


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

    # 4. Record dramatic Stockfish 17.1 showcase win for HyperFrames video
    sf_path = "/home/ubuntu/tools/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2"
    showcase = record_stockfish_showcase_game(engine, sf_path, sf_elo=2400, sims=400)
    if showcase is not None:
        sc_path = "/home/ubuntu/repos/chess-transformer/results/showcase_stockfish_game.json"
        with open(sc_path, "w", encoding="utf-8") as f:
            json.dump(showcase, f, indent=2)
        print(f"[showcase] Saved showcase game to {sc_path}", flush=True)


if __name__ == "__main__":
    main()
