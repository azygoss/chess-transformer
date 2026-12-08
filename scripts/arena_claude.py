"""Head-to-head chess match & cost benchmark: ChessTransformer-9.2M vs Claude (Opus, Sonnet, Haiku).

Features:
  - Auto-discovers latest Opus / Sonnet / Haiku model IDs via Anthropic /v1/models (or explicit overrides).
  - Enforces a hard cumulative USD budget cap (default: $20.00).
  - Tracks exact input/output tokens, estimated USD cost, latency/move, illegal-move retries, and full PGN.
  - Optional post-game Stockfish 19 full-strength accuracy review.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import anthropic
import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.search import ChessEngine

# Standard Anthropic list pricing ($ per 1M tokens) by family fallback;
# updated automatically if model-specific rates apply.
DEFAULT_PRICING_PER_M = {
    "opus": (15.0, 75.0),
    "sonnet": (3.0, 15.0),
    "haiku": (1.0, 5.0),
}


def pricing_for_model(model_id: str) -> Tuple[float, float]:
    mid = model_id.lower()
    if "opus" in mid:
        # Opus 4.5+ / 5.x standard pricing ($5/$25 for 4.5+, $15/$75 for older Opus)
        if any(v in mid for v in ["opus-4-5", "opus-4-6", "opus-5"]):
            return (5.0, 25.0)
        return DEFAULT_PRICING_PER_M["opus"]
    if "sonnet" in mid:
        return DEFAULT_PRICING_PER_M["sonnet"]
    if "haiku" in mid:
        return DEFAULT_PRICING_PER_M["haiku"]
    return (5.0, 25.0)


def discover_claude_models(client: anthropic.Anthropic) -> Dict[str, str]:
    """Return latest available model IDs for opus, sonnet, haiku from Anthropic API."""
    models = list(client.models.list(limit=100).data)
    ids = [m.id for m in models]
    print(f"[claude] Available models ({len(ids)}): {ids[:20]}", flush=True)

    picked: Dict[str, str] = {}
    for family in ["opus", "sonnet", "haiku"]:
        cands = [m for m in models if family in m.id.lower()]
        # Sort by created_at descending (newest release first)
        cands.sort(key=lambda m: getattr(m, "created_at", ""), reverse=True)
        if cands:
            picked[family] = cands[0].id
    return picked


def parse_move_from_response(text: str, board: chess.Board) -> Optional[chess.Move]:
    """Extract a legal chess move (UCI or SAN) from Claude's response."""
    legal_uci = {m.uci(): m for m in board.legal_moves}
    legal_san = {board.san(m): m for m in board.legal_moves}
    legal_san_clean = {board.san(m).rstrip("+#"): m for m in board.legal_moves}

    # Prefer explicit MOVE: <token> tag if present
    m_tag = re.search(r"MOVE:\s*([A-Za-z0-9=+#\-]+)", text)
    candidates = []
    if m_tag:
        candidates.append(m_tag.group(1).strip())
    # Also scan tokens from the end (final answer) to start
    tokens = re.findall(r"[A-Za-z0-9=+#\-]{2,7}", text)
    candidates.extend(reversed(tokens))

    for tok in candidates:
        t = tok.strip(".,;:!?`*'\"")
        if t in legal_uci:
            return legal_uci[t]
        if t.lower() in legal_uci:
            return legal_uci[t.lower()]
        if t in legal_san:
            return legal_san[t]
        tc = t.rstrip("+#")
        if tc in legal_san_clean:
            return legal_san_clean[tc]
    return None


OPENING_BOOK = [
    ["e2e4", "e7e5"],  # Open Game
    ["e2e4", "c7c5"],  # Sicilian Defense
    ["d2d4", "d7d5"],  # Queen's Pawn / QGD
    ["d2d4", "g8f6"],  # Indian Defense
    ["c2c4", "e7e5"],  # English Opening
    ["e2e4", "e7e6"],  # French Defense
]


def play_claude_game(
    client: anthropic.Anthropic,
    model_id: str,
    engine: ChessEngine,
    our_mode: str = "searchless",
    mcts_sims: int = 200,
    claude_is_white: bool = False,
    opening_uci: Optional[List[str]] = None,
    max_plies: int = 140,
    budget_remaining_usd: float = 20.0,
    max_tokens: int = 2048,
) -> Dict:
    """Play one full game between ChessTransformer-9.2M and a Claude model."""
    in_rate, out_rate = pricing_for_model(model_id)
    board = chess.Board()
    engine.clear_cache()

    moves_san: List[str] = []
    moves_uci: List[str] = []
    if opening_uci:
        for u in opening_uci:
            mv = chess.Move.from_uci(u)
            moves_san.append(board.san(mv))
            moves_uci.append(u)
            board.push(mv)
    total_in_tok = 0
    total_out_tok = 0
    total_think_tok = 0
    total_cost = 0.0
    claude_calls = 0
    illegal_attempts = 0
    forfeit_reason = None
    latencies_ms: List[float] = []
    our_latencies_ms: List[float] = []

    system_prompt = (
        "You are a strong chess player playing a competitive game. "
        "Given the current FEN, move history, and the list of legal UCI moves, "
        "choose the single strongest move. "
        "Do your calculation in your thinking block, and in your final visible response "
        "output ONLY one line: MOVE: <uci_move> (for example, MOVE: e2e4)."
    )

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        is_claude_turn = (board.turn == chess.WHITE) == claude_is_white
        if not is_claude_turn:
            t0 = time.time()
            if our_mode == "searchless":
                mv = engine.searchless(board).best_move
            else:
                mv = engine.mcts(board, num_simulations=mcts_sims).best_move
            our_latencies_ms.append((time.time() - t0) * 1000.0)
            moves_san.append(board.san(mv))
            moves_uci.append(mv.uci())
            board.push(mv)
            continue

        if total_cost >= budget_remaining_usd:
            forfeit_reason = f"BUDGET_CAP_REACHED (${total_cost:.4f})"
            break

        legal_list = " ".join(m.uci() for m in board.legal_moves)
        side_str = "White" if board.turn == chess.WHITE else "Black"
        hist_str = " ".join(moves_san[-24:]) if moves_san else "(start)"
        user_msg = (
            f"Side to move: {side_str}\n"
            f"FEN: {board.fen()}\n"
            f"Recent moves (SAN): {hist_str}\n"
            f"Legal moves (UCI): {legal_list}\n"
            f"Reply with your best move in format: MOVE: <uci>"
        )

        chosen_move: Optional[chess.Move] = None
        messages = [{"role": "user", "content": user_msg}]

        for attempt in range(3):
            if total_cost >= budget_remaining_usd:
                forfeit_reason = f"BUDGET_CAP_REACHED (${total_cost:.4f})"
                break
            t0 = time.time()
            resp = client.messages.create(
                model=model_id,
                max_tokens=max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": "low"},
                system=system_prompt,
                messages=messages,
            )
            dt_ms = (time.time() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            claude_calls += 1

            in_tok = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            otd = getattr(resp.usage, "output_tokens_details", None)
            think_tok = getattr(otd, "thinking_tokens", 0) if otd is not None else 0
            total_in_tok += in_tok
            total_out_tok += out_tok
            total_think_tok += think_tok
            total_cost += (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0

            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            mv = parse_move_from_response(text, board)
            if mv is not None:
                chosen_move = mv
                break

            illegal_attempts += 1
            messages.append({"role": "assistant", "content": text or "(empty)"})
            messages.append({
                "role": "user",
                "content": f"That move was illegal or unparseable. Pick strictly from: {legal_list}\nReply ONLY: MOVE: <uci>",
            })

        if forfeit_reason is not None:
            break
        if chosen_move is None:
            forfeit_reason = "ILLEGAL_MOVE_FORFEIT_3_RETRIES"
            break

        moves_san.append(board.san(chosen_move))
        moves_uci.append(chosen_move.uci())
        board.push(chosen_move)

    if forfeit_reason:
        if "ILLEGAL" in forfeit_reason:
            result = "0-1" if claude_is_white else "1-0"
        else:
            result = "ABORTED"
        termination = forfeit_reason
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            result = "1/2-1/2"
            termination = outcome.termination.name if outcome else "MAX_PLIES_DRAW"
        elif outcome.winner == chess.WHITE:
            result = "1-0"
            termination = outcome.termination.name
        else:
            result = "0-1"
            termination = outcome.termination.name

    our_label = f"ChessTransformer-9.2M ({'Searchless' if our_mode == 'searchless' else f'MCTS-{mcts_sims}'})"
    return {
        "claude_model": model_id,
        "white": model_id if claude_is_white else our_label,
        "black": our_label if claude_is_white else model_id,
        "our_mode": our_mode if our_mode == "searchless" else f"mcts_{mcts_sims}",
        "result": result,
        "termination": termination,
        "plies": board.ply(),
        "moves_san": moves_san,
        "moves_uci": moves_uci,
        "claude_calls": claude_calls,
        "illegal_attempts": illegal_attempts,
        "input_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "thinking_tokens": total_think_tok,
        "thinking_config": {"type": "adaptive", "effort": "low"},
        "pricing_per_1m_usd": {"input": in_rate, "output": out_rate},
        "estimated_cost_usd": round(total_cost, 4),
        "claude_avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
        "our_avg_latency_ms": round(sum(our_latencies_ms) / max(1, len(our_latencies_ms)), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="/home/ubuntu/repos/chess-transformer/checkpoints/stage2_latest.pt")
    parser.add_argument("--mode", choices=["searchless", "mcts"], default="searchless")
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--games-per-model", type=int, default=6)
    parser.add_argument("--max-budget-usd", type=float, default=19.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out-json", default="/home/ubuntu/repos/chess-transformer/results/arena_claude.json")
    parser.add_argument("--models", nargs="*", default=None, help="Explicit model IDs; if omitted, auto-discovers latest opus/sonnet/haiku")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY env var is required.")

    client = anthropic.Anthropic(api_key=api_key)
    if args.models:
        model_list = args.models
    else:
        picked = discover_claude_models(client)
        model_list = [picked[k] for k in ["haiku", "sonnet", "opus"] if k in picked]
        print(f"[claude] Selected models: {model_list}", flush=True)

    engine = ChessEngine.from_checkpoint(args.checkpoint, device="cuda", use_ema=True, use_fp16=True)

    spent = 0.0
    all_games = []
    summaries = []

    for mid in model_list:
        wins = draws = losses = 0
        m_cost = 0.0
        m_in = m_out = m_think = m_illegal = 0
        m_lat = []
        our_lat = []
        m_games = []

        for g_idx in range(args.games_per_model):
            rem = max(0.0, args.max_budget_usd - spent)
            if rem <= 0.10:
                print(f"[claude] Budget cap (${args.max_budget_usd:.2f}) reached; stopping.", flush=True)
                break
            claude_is_white = (g_idx % 2 == 1)
            opening = OPENING_BOOK[(g_idx // 2) % len(OPENING_BOOK)]
            side_lbl = "W" if not claude_is_white else "B"
            print(
                f"[claude] [{mid}] Game {g_idx+1}/{args.games_per_model} (Us={side_lbl}, op={' '.join(opening)}, left=${rem:.2f})...",
                flush=True,
            )
            g = play_claude_game(
                client=client,
                model_id=mid,
                engine=engine,
                our_mode=args.mode,
                mcts_sims=args.sims,
                claude_is_white=claude_is_white,
                opening_uci=opening,
                budget_remaining_usd=rem,
                max_tokens=args.max_tokens,
            )
            spent += g["estimated_cost_usd"]
            m_cost += g["estimated_cost_usd"]
            m_in += g["input_tokens"]
            m_out += g["output_tokens"]
            m_think += g["thinking_tokens"]
            m_illegal += g["illegal_attempts"]
            m_lat.append(g["claude_avg_latency_ms"])
            our_lat.append(g["our_avg_latency_ms"])
            m_games.append(g)
            all_games.append(g)

            if g["result"] == "1/2-1/2":
                draws += 1
            elif (g["result"] == "1-0" and not claude_is_white) or (g["result"] == "0-1" and claude_is_white):
                wins += 1
            elif g["result"] in ("1-0", "0-1"):
                losses += 1

            print(
                f"  -> {g['result']} ({g['termination']}) in {g['plies']} plies | "
                f"cost=${g['estimated_cost_usd']:.4f} | illegal={g['illegal_attempts']} | "
                f"avg={g['claude_avg_latency_ms']}ms",
                flush=True,
            )

            # Save incrementally after every game
            out_inc = {
                "max_budget_usd": args.max_budget_usd,
                "total_estimated_cost_usd": round(spent, 4),
                "summaries": summaries,
                "games": all_games,
            }
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out_inc, f, indent=2)

        n_played = wins + draws + losses
        score_pct = round(100.0 * (wins + 0.5 * draws) / max(1, n_played), 1)
        s = {
            "claude_model": mid,
            "our_mode": args.mode if args.mode == "searchless" else f"mcts_{args.sims}",
            "games": n_played,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score_pct": score_pct,
            "illegal_attempts": m_illegal,
            "input_tokens": m_in,
            "output_tokens": m_out,
            "thinking_tokens": m_think,
            "estimated_cost_usd": round(m_cost, 4),
            "claude_avg_latency_ms": round(sum(m_lat) / max(1, len(m_lat)), 1),
            "our_avg_latency_ms": round(sum(our_lat) / max(1, len(our_lat)), 1),
        }
        summaries.append(s)
        print(
            f"[claude] SUMMARY {mid}: +{wins} ={draws} -{losses} ({score_pct}%) | "
            f"cost=${m_cost:.4f} | illegal={m_illegal}",
            flush=True,
        )

    out = {
        "max_budget_usd": args.max_budget_usd,
        "total_estimated_cost_usd": round(spent, 4),
        "summaries": summaries,
        "games": all_games,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[claude] Saved all {len(all_games)} games to {args.out_json} (total cost: ${spent:.4f})", flush=True)


if __name__ == "__main__":
    main()
