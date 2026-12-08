"""Canonical board representation, exact 1858-move vocabulary, and WDL conversion.

All positions are canonicalized to the side-to-move's perspective (as if White to move):
- When Black is to move, the board is vertically mirrored (rank r -> 7 - r, file unchanged),
  piece colors are swapped, castling rights are swapped, en passant square is mirrored,
  moves are vertically mirrored, and centipawn/mate scores are negated.

Square indexing follows python-chess: sq = rank * 8 + file (a1=0, h1=7, a8=56, h8=63).
Piece token IDs (0..12):
  0: empty
  1..6: our Pawn, Knight, Bishop, Rook, Queen, King
  7..12: opponent Pawn, Knight, Bishop, Rook, Queen, King
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

# ---------------------------------------------------------------------------
# Exact 1,858-move canonical policy table (LC0 / AlphaZero move geometry)
# ---------------------------------------------------------------------------

UNDERPROMO_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
UNDERPROMO_CHAR = {chess.KNIGHT: "n", chess.BISHOP: "b", chess.ROOK: "r"}
CHAR_TO_UNDERPROMO = {"n": chess.KNIGHT, "b": chess.BISHOP, "r": chess.ROOK}


def _build_move_tables():
    move_to_idx: Dict[Tuple[int, int, Optional[int]], int] = {}
    idx_to_move: List[Tuple[int, int, Optional[int]]] = []
    from_sqs: List[int] = []
    to_sqs: List[int] = []
    promo_types: List[int] = []  # 0 = none/queen, 1 = N, 2 = B, 3 = R

    # 1. All queen-like ray moves + knight moves (1456 + 336 = 1792)
    queen_dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    knight_dirs = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]

    for f_sq in range(64):
        fr, ff = divmod(f_sq, 8)
        for dr, df in queen_dirs:
            r, f = fr + dr, ff + df
            while 0 <= r < 8 and 0 <= f < 8:
                t_sq = r * 8 + f
                key = (f_sq, t_sq, None)
                move_to_idx[key] = len(idx_to_move)
                idx_to_move.append(key)
                from_sqs.append(f_sq)
                to_sqs.append(t_sq)
                promo_types.append(0)
                r += dr
                f += df
        for dr, df in knight_dirs:
            r, f = fr + dr, ff + df
            if 0 <= r < 8 and 0 <= f < 8:
                t_sq = r * 8 + f
                key = (f_sq, t_sq, None)
                move_to_idx[key] = len(idx_to_move)
                idx_to_move.append(key)
                from_sqs.append(f_sq)
                to_sqs.append(t_sq)
                promo_types.append(0)

    # 2. All underpromotions (rank 6 -> rank 7, |df| <= 1, promo in {N, B, R}: 22 * 3 = 66)
    for ff in range(8):
        f_sq = 6 * 8 + ff
        for df in (-1, 0, 1):
            tf = ff + df
            if 0 <= tf < 8:
                t_sq = 7 * 8 + tf
                for p_idx, p_piece in enumerate(UNDERPROMO_PIECES, start=1):
                    key = (f_sq, t_sq, p_piece)
                    move_to_idx[key] = len(idx_to_move)
                    idx_to_move.append(key)
                    from_sqs.append(f_sq)
                    to_sqs.append(t_sq)
                    promo_types.append(p_idx)

    return (
        move_to_idx,
        idx_to_move,
        np.array(from_sqs, dtype=np.int64),
        np.array(to_sqs, dtype=np.int64),
        np.array(promo_types, dtype=np.int64),
    )


MOVE_TO_IDX, IDX_TO_MOVE, POLICY_FROM_SQ, POLICY_TO_SQ, POLICY_PROMO_TYPE = _build_move_tables()
NUM_MOVES = len(IDX_TO_MOVE)
assert NUM_MOVES == 1858, f"Expected 1858 canonical moves, got {NUM_MOVES}"


def flip_square(sq: int) -> int:
    """Mirror a square vertically (rank r -> 7 - r, file unchanged)."""
    return sq ^ 56


def move_to_index(move: chess.Move, turn: bool) -> int:
    """Convert a python-chess Move into canonical [0..1857] index for side `turn`."""
    f_sq = move.from_square
    t_sq = move.to_square
    if turn == chess.BLACK:
        f_sq = flip_square(f_sq)
        t_sq = flip_square(t_sq)
    promo = move.promotion
    if promo == chess.QUEEN:
        promo = None
    return MOVE_TO_IDX[(f_sq, t_sq, promo)]


def uci_to_index(uci: str, is_black_turn: bool) -> int:
    """Fast UCI string -> canonical [0..1857] move index without creating chess.Move."""
    ff = ord(uci[0]) - 97
    fr = ord(uci[1]) - 49
    tf = ord(uci[2]) - 97
    tr = ord(uci[3]) - 49
    if is_black_turn:
        fr = 7 - fr
        tr = 7 - tr
    f_sq = (fr << 3) | ff
    t_sq = (tr << 3) | tf
    promo = None
    if len(uci) == 5:
        pc = uci[4]
        if pc != "q":
            promo = CHAR_TO_UNDERPROMO.get(pc)
    return MOVE_TO_IDX[(f_sq, t_sq, promo)]


def index_to_move(idx: int, board: chess.Board) -> chess.Move:
    """Convert canonical policy index [0..1857] back to a python-chess Move on `board`."""
    f_sq, t_sq, promo = IDX_TO_MOVE[idx]
    if board.turn == chess.BLACK:
        f_sq = flip_square(f_sq)
        t_sq = flip_square(t_sq)
    # If a pawn moves to the back rank and promo is None, it is a Queen promotion
    if promo is None:
        piece = board.piece_at(f_sq)
        if piece is not None and piece.piece_type == chess.PAWN:
            to_rank = chess.square_rank(t_sq)
            if to_rank == 7 or to_rank == 0:
                promo = chess.QUEEN
    return chess.Move(f_sq, t_sq, promotion=promo)


# ---------------------------------------------------------------------------
# Fast FEN -> canonical (board_uint8[64], meta_uint8) encoder
# ---------------------------------------------------------------------------

_WHITE_PIECE_MAP = {
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}
_BLACK_PIECE_MAP = {
    "p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6,
    "P": 7, "N": 8, "B": 9, "R": 10, "Q": 11, "K": 12,
}


def encode_fen(fen: str) -> Tuple[np.ndarray, int, bool]:
    """Fast pure-Python FEN -> (board[64] uint8, meta uint8, is_black_turn).

    meta bits:
      bit 0: our kingside castling
      bit 1: our queenside castling
      bit 2: opp kingside castling
      bit 3: opp queenside castling
      bits 4..7: en passant file (0=none, 1..8=files a..h)
    """
    parts = fen.split(" ")
    board_str = parts[0]
    is_black = parts[1] == "b"
    castling_str = parts[2]
    ep_str = parts[3]

    arr = np.zeros(64, dtype=np.uint8)
    pmap = _BLACK_PIECE_MAP if is_black else _WHITE_PIECE_MAP

    rank = 7
    file = 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file = 0
        elif "1" <= ch <= "8":
            file += ord(ch) - 48
        else:
            r = (7 - rank) if is_black else rank
            arr[(r << 3) | file] = pmap[ch]
            file += 1

    meta = 0
    if castling_str != "-":
        if is_black:
            if "k" in castling_str:
                meta |= 1
            if "q" in castling_str:
                meta |= 2
            if "K" in castling_str:
                meta |= 4
            if "Q" in castling_str:
                meta |= 8
        else:
            if "K" in castling_str:
                meta |= 1
            if "Q" in castling_str:
                meta |= 2
            if "k" in castling_str:
                meta |= 4
            if "q" in castling_str:
                meta |= 8

    if ep_str != "-":
        ep_file = ord(ep_str[0]) - 96  # 1..8
        meta |= (ep_file << 4)

    return arr, meta, is_black


def encode_board(board: chess.Board) -> Tuple[np.ndarray, int]:
    """Encode a python-chess Board to canonical (board[64] uint8, meta uint8)."""
    is_black = board.turn == chess.BLACK
    arr = np.zeros(64, dtype=np.uint8)

    for sq, piece in board.piece_map().items():
        csq = flip_square(sq) if is_black else sq
        pt = piece.piece_type  # 1..6 (P,N,B,R,Q,K)
        is_ours = (piece.color == board.turn)
        arr[csq] = pt if is_ours else (pt + 6)

    meta = 0
    if is_black:
        if board.has_kingside_castling_rights(chess.BLACK):
            meta |= 1
        if board.has_queenside_castling_rights(chess.BLACK):
            meta |= 2
        if board.has_kingside_castling_rights(chess.WHITE):
            meta |= 4
        if board.has_queenside_castling_rights(chess.WHITE):
            meta |= 8
    else:
        if board.has_kingside_castling_rights(chess.WHITE):
            meta |= 1
        if board.has_queenside_castling_rights(chess.WHITE):
            meta |= 2
        if board.has_kingside_castling_rights(chess.BLACK):
            meta |= 4
        if board.has_queenside_castling_rights(chess.BLACK):
            meta |= 8

    if board.ep_square is not None and board.has_legal_en_passant():
        ep_file = chess.square_file(board.ep_square) + 1  # 1..8
        meta |= (ep_file << 4)

    return arr, meta


# ---------------------------------------------------------------------------
# Stockfish CP / Mate -> smooth WDL [Win, Draw, Loss] & scalar win-prob
# ---------------------------------------------------------------------------

def cp_or_mate_to_wdl(cp: Optional[int], mate: Optional[int], is_black_turn: bool) -> Tuple[float, float, float, int]:
    """Convert White-perspective Stockfish cp/mate to side-to-move (W, D, L, clamped_cp).

    Uses a calibrated Lichess/Stockfish WDL model:
      - Forced mate for us -> (1.0, 0.0, 0.0, +10000)
      - Forced mate against us -> (0.0, 0.0, 1.0, -10000)
      - Centipawn score `s` (from side-to-move perspective):
          win  = sigmoid((s - 100) / 115)  [calibrated so s=0 -> ~0.29 W / 0.42 D / 0.29 L,
                                             s=+200 -> ~0.70 W / 0.24 D / 0.06 L,
                                             s=+500 -> ~0.97 W / 0.03 D / 0.00 L]
    """
    if mate is not None:
        s_mate = -mate if is_black_turn else mate
        if s_mate > 0:
            return 1.0, 0.0, 0.0, 10000
        elif s_mate < 0:
            return 0.0, 0.0, 1.0, -10000
        else:
            return 0.0, 1.0, 0.0, 0

    assert cp is not None
    s = -cp if is_black_turn else cp
    clamped = max(-9999, min(9999, int(s)))

    # Standard smooth symmetric WDL curve:
    # P(Win)  = 1 / (1 + exp(-(s - 110) / 110))
    # P(Loss) = 1 / (1 + exp(-(-s - 110) / 110))
    # P(Draw) = 1 - P(Win) - P(Loss) (guaranteed >= 0 since (s-110) + (-s-110) = -220 < 0)
    x_w = max(-30.0, min(30.0, (clamped - 110.0) / 110.0))
    x_l = max(-30.0, min(30.0, (-clamped - 110.0) / 110.0))
    p_w = 1.0 / (1.0 + math.exp(-x_w))
    p_l = 1.0 / (1.0 + math.exp(-x_l))
    p_d = max(0.0, 1.0 - p_w - p_l)
    total = p_w + p_d + p_l
    return p_w / total, p_d / total, p_l / total, clamped
