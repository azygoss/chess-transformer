"""FastAPI web server for interactive ChessTransformer gameplay (Searchless & MCTS)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.search import ChessEngine

app = FastAPI(title="ChessTransformer 9.2M")
ENGINE: Optional[ChessEngine] = None
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class MoveRequest(BaseModel):
    fen: str
    mode: str = "mcts"          # "searchless" | "mcts"
    simulations: int = 200
    temperature: float = 0.0


class EvalRequest(BaseModel):
    fen: str


class PushRequest(BaseModel):
    fen: str
    uci: str


@app.post("/api/push")
def push_move(req: PushRequest):
    try:
        board = chess.Board(req.fen)
        mv = chess.Move.from_uci(req.uci)
        if mv not in board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move: {req.uci}")
        san = board.san(mv)
        board.push(mv)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "fen": board.fen(),
        "san": san,
        "turn": "w" if board.turn == chess.WHITE else "b",
        "legal_moves": [m.uci() for m in board.legal_moves],
        "is_game_over": board.is_game_over(claim_draw=True),
        "result": board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None,
        "in_check": board.is_check(),
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/info")
def info():
    assert ENGINE is not None
    return {
        "name": "ChessTransformer-9.2M",
        "parameters": ENGINE.model.count_parameters(),
        "config": ENGINE.model.config.to_dict(),
        "device": ENGINE.device,
    }


@app.post("/api/legal")
def legal_moves(req: EvalRequest):
    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "legal_moves": [mv.uci() for mv in board.legal_moves],
        "is_game_over": board.is_game_over(claim_draw=True),
        "result": board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None,
        "in_check": board.is_check(),
    }


@app.post("/api/move")
def engine_move(req: MoveRequest):
    assert ENGINE is not None
    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if board.is_game_over(claim_draw=True):
        return {
            "fen": board.fen(),
            "best_move": None,
            "is_game_over": True,
            "result": board.result(claim_draw=True),
        }

    t0 = time.time()
    if req.mode == "searchless":
        res = ENGINE.searchless(board, temperature=req.temperature)
    else:
        sims = max(1, min(2000, int(req.simulations)))
        res = ENGINE.mcts(board, num_simulations=sims)
    elapsed_ms = round((time.time() - t0) * 1000.0, 1)

    san = board.san(res.best_move)
    is_white_move = board.turn == chess.WHITE
    board.push(res.best_move)

    # Convert WDL and CP to White's perspective for consistent UI bar
    w, d, l = res.wdl
    if not is_white_move:
        w, l = l, w
    cp_white = res.cp_est if is_white_move else -res.cp_est

    return {
        "best_move": res.best_move.uci(),
        "san": san,
        "fen": board.fen(),
        "wdl_white": [round(w, 4), round(d, 4), round(l, 4)],
        "cp_white": round(cp_white, 1),
        "top_moves": res.top_moves,
        "nodes": res.nodes,
        "mode": res.mode,
        "elapsed_ms": elapsed_ms,
        "is_game_over": board.is_game_over(claim_draw=True),
        "result": board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None,
        "in_check": board.is_check(),
        "legal_moves": [mv.uci() for mv in board.legal_moves],
    }


def main():
    global ENGINE
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    ENGINE = ChessEngine.from_checkpoint(args.checkpoint, device=args.device)
    print(f"[web] Loaded {args.checkpoint} ({ENGINE.model.count_parameters():,} params) on {ENGINE.device}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
