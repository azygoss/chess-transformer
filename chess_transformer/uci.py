#!/usr/bin/env python3
"""UCI-compliant Chess Engine wrapper for ChessTransformer (Searchless & MCTS modes).

Usage:
  python -m chess_transformer.uci --checkpoint checkpoints/stage2_best.pt --mode mcts --simulations 200
"""

from __future__ import annotations

import argparse
import sys

import chess

from chess_transformer.search import ChessEngine


def run_uci(engine: ChessEngine, default_mode: str = "mcts", default_sims: int = 200) -> None:
    board = chess.Board()
    mode = default_mode
    simulations = default_sims

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            print("id name ChessTransformer-9.2M", flush=True)
            print("id author azygoss", flush=True)
            print(f"option name Mode type combo default {mode} var searchless var mcts", flush=True)
            print(f"option name Simulations type spin default {simulations} min 1 max 10000", flush=True)
            print("uciok", flush=True)

        elif cmd == "isready":
            print("readyok", flush=True)

        elif cmd == "setoption":
            # setoption name <Name> value <Value>
            if "name" in tokens and "value" in tokens:
                ni = tokens.index("name") + 1
                vi = tokens.index("value")
                opt_name = " ".join(tokens[ni:vi]).lower()
                opt_val = " ".join(tokens[vi + 1 :]).strip()
                if opt_name == "mode" and opt_val in ("searchless", "mcts"):
                    mode = opt_val
                elif opt_name == "simulations":
                    try:
                        simulations = max(1, int(opt_val))
                    except ValueError:
                        pass

        elif cmd == "ucinewgame":
            board = chess.Board()
            engine.clear_cache()

        elif cmd == "position":
            idx = 1
            if idx < len(tokens) and tokens[idx] == "startpos":
                board = chess.Board()
                idx += 1
            elif idx < len(tokens) and tokens[idx] == "fen":
                idx += 1
                fen_parts = []
                while idx < len(tokens) and tokens[idx] != "moves":
                    fen_parts.append(tokens[idx])
                    idx += 1
                board = chess.Board(" ".join(fen_parts))
            if idx < len(tokens) and tokens[idx] == "moves":
                for uci_mv in tokens[idx + 1 :]:
                    board.push_uci(uci_mv)

        elif cmd == "go":
            sims = simulations
            if "nodes" in tokens:
                ni = tokens.index("nodes")
                if ni + 1 < len(tokens):
                    try:
                        sims = max(1, int(tokens[ni + 1]))
                    except ValueError:
                        pass

            if mode == "searchless" or sims <= 1:
                res = engine.searchless(board)
            else:
                res = engine.mcts(board, num_simulations=sims)

            cp_int = int(round(res.cp_est))
            print(
                f"info depth 1 nodes {res.nodes} score cp {cp_int} pv {res.best_move.uci()}",
                flush=True,
            )
            print(f"bestmove {res.best_move.uci()}", flush=True)

        elif cmd == "quit":
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, default="mcts", choices=["searchless", "mcts"])
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    engine = ChessEngine.from_checkpoint(args.checkpoint, device=args.device)
    run_uci(engine, default_mode=args.mode, default_sims=args.simulations)


if __name__ == "__main__":
    main()
