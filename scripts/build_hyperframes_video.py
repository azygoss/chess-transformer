"""Generate a fast, buttery-smooth 60fps 1080p HyperFrames HTML/GSAP composition
for the ChessTransformer-9.2M vs Stockfish 17.1 showcase checkmate game.
"""

from __future__ import annotations

import json
import os
import chess

# Crisp Wikimedia/Staunton-inspired inline SVG inner paths (viewBox 0 0 45 45)
PIECE_SVGS = {
    "wP": '<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fff" stroke="#18181b" stroke-width="1.6" stroke-linecap="round"/>',
    "bP": '<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#18181b" stroke="#e4e4e7" stroke-width="1.2" stroke-linecap="round"/>',
    "wR": '<g fill="#fff" stroke="#18181b" stroke-width="1.5" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/></g>',
    "bR": '<g fill="#18181b" stroke="#e4e4e7" stroke-width="1.15" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/><path d="M14 29.5v-13h17v13H14z"/><path d="M14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/></g>',
    "wN": '<g fill="#fff" stroke="#18181b" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1.2" fill="#18181b"/></g>',
    "bN": '<g fill="#18181b" stroke="#e4e4e7" stroke-width="1.15" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1.2" fill="#e4e4e7"/></g>',
    "wB": '<g fill="#fff" stroke="#18181b" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none"/></g>',
    "bB": '<g fill="#18181b" stroke="#e4e4e7" stroke-width="1.15" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none"/></g>',
    "wQ": '<g fill="#fff" stroke="#18181b" stroke-width="1.5" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/></g>',
    "bQ": '<g fill="#18181b" stroke="#e4e4e7" stroke-width="1.15" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/></g>',
    "wK": '<g fill="#fff" stroke="#18181b" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0" fill="none"/></g>',
    "bK": '<g fill="#18181b" stroke="#e4e4e7" stroke-width="1.15" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0" fill="none"/></g>',
}


def build_timeline_events(game: dict):
    """Track every persistent piece ID across all plies for smooth GSAP sliding."""
    board = chess.Board()
    pieces = {}          # sq -> piece_id
    initial_pieces = []  # [{"id", "code", "sq"}]
    for sq in range(64):
        p = board.piece_at(sq)
        if p is not None:
            color = "w" if p.color == chess.WHITE else "b"
            code = color + p.symbol().upper()
            pid = f"p_{code}_{chess.square_name(sq)}"
            pieces[sq] = pid
            initial_pieces.append({"id": pid, "code": code, "sq": sq})

    events = []
    for f in game["frames"][1:]:
        mv = chess.Move.from_uci(f["uci"])
        from_sq = mv.from_square
        to_sq = mv.to_square
        moving_id = pieces.pop(from_sq)

        captured_id = None
        if board.is_en_passant(mv):
            cap_sq = to_sq - 8 if board.turn == chess.WHITE else to_sq + 8
            captured_id = pieces.pop(cap_sq, None)
        elif to_sq in pieces:
            captured_id = pieces.pop(to_sq)

        pieces[to_sq] = moving_id

        rook_slide = None
        if board.is_castling(mv):
            if to_sq == chess.G1:
                r_from, r_to = chess.H1, chess.F1
            elif to_sq == chess.C1:
                r_from, r_to = chess.A1, chess.D1
            elif to_sq == chess.G8:
                r_from, r_to = chess.H8, chess.F8
            else:
                r_from, r_to = chess.A8, chess.D8
            r_id = pieces.pop(r_from)
            pieces[r_to] = r_id
            rook_slide = {"id": r_id, "to_sq": r_to}

        board.push(mv)
        check_king_sq = board.king(board.turn) if board.is_check() else -1

        events.append({
            "ply": f["ply"],
            "san": f["san"],
            "uci": f["uci"],
            "mover": f["mover"],
            "from_sq": from_sq,
            "to_sq": to_sq,
            "moving_id": moving_id,
            "captured_id": captured_id,
            "rook_slide": rook_slide,
            "wdl_white": f["wdl_white"],
            "cp_white": f["cp_white"],
            "is_check": f["is_check"],
            "check_king_sq": check_king_sq,
        })

    return initial_pieces, events


def main():
    game_path = "/home/ubuntu/repos/chess-transformer/results/showcase_stockfish_game.json"
    out_dir = "/home/ubuntu/repos/chess-transformer/video_stockfish"
    os.makedirs(out_dir, exist_ok=True)

    with open(game_path, "r", encoding="utf-8") as f:
        game = json.load(f)

    initial_pieces, events = build_timeline_events(game)

    intro_s = 1.2
    ply_s = 0.34
    outro_s = 2.8
    total_duration = round(intro_s + len(events) * ply_s + outro_s, 2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ChessTransformer-9.2M vs Stockfish 17.1</title>
<script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1920px;
    height: 1080px;
    overflow: hidden;
    background: #070b14;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    color: #f1f5f9;
  }}
  #root {{
    position: relative;
    width: 1920px;
    height: 1080px;
    background:
      radial-gradient(circle at 22% 18%, rgba(59, 130, 246, 0.16), transparent 45%),
      radial-gradient(circle at 82% 85%, rgba(16, 185, 129, 0.14), transparent 48%),
      linear-gradient(135deg, #070b14 0%, #0d1424 52%, #090e1a 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 44px;
    padding: 46px 64px;
  }}

  /* Left Eval Bar */
  .eval-col {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    height: 920px;
  }}
  .eval-label {{
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #e2e8f0;
    font-variant-numeric: tabular-nums;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 6px 12px;
    border-radius: 8px;
    min-width: 78px;
    text-align: center;
  }}
  .eval-bar {{
    position: relative;
    width: 34px;
    flex: 1;
    border-radius: 12px;
    overflow: hidden;
    background: #1e293b;
    border: 2px solid rgba(148, 163, 184, 0.28);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
  }}
  #eval-white {{
    position: absolute;
    left: 0;
    bottom: 0;
    width: 100%;
    height: 52%;
    background: linear-gradient(180deg, #ffffff 0%, #dbeafe 100%);
  }}
  .eval-mid {{
    position: absolute;
    left: 0;
    top: 50%;
    width: 100%;
    height: 2px;
    background: rgba(245, 158, 11, 0.75);
    z-index: 2;
  }}

  /* Center Board Stage */
  .board-wrap {{
    position: relative;
    width: 920px;
    height: 920px;
    border-radius: 18px;
    padding: 14px;
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 28px 80px rgba(0, 0, 0, 0.75), 0 0 0 1px rgba(255,255,255,0.04) inset;
  }}
  #board {{
    position: relative;
    width: 892px;
    height: 892px;
    border-radius: 10px;
    overflow: hidden;
  }}
  .sq {{
    position: absolute;
    width: 111.5px;
    height: 111.5px;
  }}
  .sq.light {{ background: #eeeed2; }}
  .sq.dark  {{ background: #6f9653; }}
  .coord-rank {{
    position: absolute;
    top: 4px;
    left: 6px;
    font-size: 14px;
    font-weight: 800;
    opacity: 0.75;
    pointer-events: none;
  }}
  .coord-file {{
    position: absolute;
    bottom: 3px;
    right: 6px;
    font-size: 14px;
    font-weight: 800;
    opacity: 0.75;
    pointer-events: none;
  }}
  .sq.light .coord-rank, .sq.light .coord-file {{ color: #6f9653; }}
  .sq.dark  .coord-rank, .sq.dark  .coord-file {{ color: #eeeed2; }}

  .hl-sq {{
    position: absolute;
    width: 111.5px;
    height: 111.5px;
    background: rgba(245, 198, 43, 0.56);
    opacity: 0;
    pointer-events: none;
    z-index: 3;
  }}
  #check-ring {{
    position: absolute;
    width: 111.5px;
    height: 111.5px;
    background: radial-gradient(circle, rgba(239,68,68,0.88) 0%, rgba(239,68,68,0.45) 55%, transparent 75%);
    opacity: 0;
    pointer-events: none;
    z-index: 4;
  }}

  .piece {{
    position: absolute;
    top: 0;
    left: 0;
    width: 111.5px;
    height: 111.5px;
    padding: 8px;
    z-index: 10;
    will-change: transform, opacity;
    filter: drop-shadow(0 5px 6px rgba(0, 0, 0, 0.36));
  }}
  .piece svg {{
    width: 100%;
    height: 100%;
    display: block;
  }}

  /* Checkmate Banner Overlay on Board */
  #mate-banner {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: rgba(7, 11, 20, 0.62);
    backdrop-filter: blur(4px);
    z-index: 30;
    opacity: 0;
    pointer-events: none;
  }}
  .mate-card {{
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96));
    border: 2px solid #10b981;
    border-radius: 24px;
    padding: 36px 56px;
    text-align: center;
    box-shadow: 0 24px 70px rgba(16, 185, 129, 0.35);
  }}
  .mate-tag {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: #34d399;
    text-transform: uppercase;
    margin-bottom: 10px;
  }}
  .mate-title {{
    font-size: 64px;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #ffffff;
    margin-bottom: 12px;
  }}
  .mate-sub {{
    font-size: 22px;
    color: #cbd5e1;
    font-weight: 600;
  }}

  /* Right HUD Panel */
  .hud {{
    width: 680px;
    height: 920px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}
  .header-card {{
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 18px;
    padding: 24px 28px;
  }}
  .eyebrow {{
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 8px;
  }}
  .title {{
    font-size: 34px;
    font-weight: 900;
    letter-spacing: -0.02em;
    line-height: 1.15;
    color: #f8fafc;
  }}
  .subtitle {{
    margin-top: 8px;
    font-size: 16px;
    color: #94a3b8;
    font-weight: 500;
  }}

  .players {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .player-card {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 16px;
    padding: 18px 22px;
  }}
  .player-card.active-white {{
    border-color: #38bdf8;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.18);
  }}
  .player-card.active-black {{
    border-color: #f59e0b;
    box-shadow: 0 0 24px rgba(245, 158, 11, 0.18);
  }}
  .p-left {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .swatch {{
    width: 22px;
    height: 22px;
    border-radius: 6px;
    border: 2px solid #64748b;
  }}
  .swatch.w {{ background: #f8fafc; }}
  .swatch.b {{ background: #0f172a; }}
  .p-name {{ font-size: 21px; font-weight: 800; color: #f8fafc; }}
  .p-meta {{ font-size: 14px; color: #94a3b8; margin-top: 2px; }}
  .p-badge {{
    font-size: 14px;
    font-weight: 800;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.15);
    color: #7dd3fc;
  }}
  .p-badge.sf {{
    background: rgba(245, 158, 11, 0.15);
    color: #fcd34d;
  }}

  .live-move-card {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 16px;
    padding: 18px 24px;
  }}
  .lm-label {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.14em; color: #94a3b8; font-weight: 700; }}
  #live-san {{ font-size: 38px; font-weight: 900; color: #38bdf8; font-variant-numeric: tabular-nums; margin-top: 2px; }}
  .wdl-box {{ text-align: right; }}
  #wdl-text {{ font-size: 17px; font-weight: 700; color: #e2e8f0; font-variant-numeric: tabular-nums; margin-top: 6px; }}
  .wdl-bar-h {{
    width: 240px;
    height: 12px;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: #1e293b;
    margin-top: 8px;
  }}
  #wdl-w {{ background: #f8fafc; width: 33%; }}
  #wdl-d {{ background: #64748b; width: 34%; }}
  #wdl-l {{ background: #0f172a; width: 33%; }}

  .history-card {{
    flex: 1;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 16px;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .h-title {{
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
  }}
  #move-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px 16px;
    font-size: 16px;
    font-family: "JetBrains Mono", "SFMono-Regular", Menlo, monospace;
    color: #cbd5e1;
  }}
  .m-row {{
    display: flex;
    gap: 8px;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(30, 41, 59, 0.72);
    color: #f1f5f9;
  }}
  .m-row.cur {{
    background: rgba(56, 189, 248, 0.28);
    color: #ffffff;
    font-weight: 700;
  }}
  .m-num {{ color: #cbd5e1; min-width: 28px; }}
</style>
</head>
<body>
<div id="root" data-composition-id="root" data-width="1920" data-height="1080" data-fps="60" data-duration="{total_duration}">
  <div class="eval-col">
    <div class="eval-label" id="eval-text">+0.2</div>
    <div class="eval-bar">
      <div id="eval-white"></div>
      <div class="eval-mid"></div>
    </div>
  </div>

  <div class="board-wrap" id="board-wrap">
    <div id="board">
      <div class="hl-sq" id="hl-from"></div>
      <div class="hl-sq" id="hl-to"></div>
      <div id="check-ring"></div>
      <div id="mate-banner">
        <div class="mate-card">
          <div class="mate-tag">Checkmate • 30 Moves</div>
          <div class="mate-title">1 – 0</div>
          <div class="mate-sub">ChessTransformer-9.2M defeats Stockfish 17.1 (2400)</div>
        </div>
      </div>
    </div>
  </div>

  <div class="hud" id="hud">
    <div class="header-card">
      <div class="eyebrow">Open-Source 9.24M Board Transformer</div>
      <div class="title">ChessTransformer vs Stockfish 17.1</div>
      <div class="subtitle">Trained in 7h on 1× Tesla T4 (36.9M Lichess positions) • 2D-RoPE + PUCT MCTS</div>
    </div>

    <div class="players">
      <div class="player-card" id="card-black">
        <div class="p-left">
          <div class="swatch b"></div>
          <div>
            <div class="p-name">Stockfish 17.1</div>
            <div class="p-meta">UCI_LimitStrength • 2400 Elo</div>
          </div>
        </div>
        <div class="p-badge sf">BLACK</div>
      </div>
      <div class="player-card" id="card-white">
        <div class="p-left">
          <div class="swatch w"></div>
          <div>
            <div class="p-name">ChessTransformer-9.2M</div>
            <div class="p-meta">MCTS-400 • 9.24M params • FP16</div>
          </div>
        </div>
        <div class="p-badge">WHITE</div>
      </div>
    </div>

    <div class="live-move-card">
      <div>
        <div class="lm-label" id="mover-label">Opening</div>
        <div id="live-san">Start</div>
      </div>
      <div class="wdl-box">
        <div class="lm-label">Model WDL (White)</div>
        <div id="wdl-text">W 29% · D 46% · L 25%</div>
        <div class="wdl-bar-h">
          <div id="wdl-w"></div>
          <div id="wdl-d"></div>
          <div id="wdl-l"></div>
        </div>
      </div>
    </div>

    <div class="history-card">
      <div class="h-title">
        <span>Game Moves</span>
        <span id="ply-counter">Move 0 / 30</span>
      </div>
      <div id="move-grid"></div>
    </div>
  </div>
</div>

<script>
const PIECE_SVGS = {json.dumps(PIECE_SVGS)};
const INITIAL_PIECES = {json.dumps(initial_pieces)};
const EVENTS = {json.dumps(events)};
const INTRO_S = {intro_s};
const PLY_S = {ply_s};
const SQ_PX = 111.5;

function sqToXY(sq) {{
  const rank = Math.floor(sq / 8);
  const file = sq % 8;
  return {{ x: file * SQ_PX, y: (7 - rank) * SQ_PX }};
}}

const boardEl = document.getElementById("board");

// 1. Build 64 board squares
const files = "abcdefgh";
for (let r = 7; r >= 0; r--) {{
  for (let f = 0; f < 8; f++) {{
    const sq = document.createElement("div");
    sq.className = "sq " + ((r + f) % 2 === 1 ? "light" : "dark");
    sq.style.left = (f * SQ_PX) + "px";
    sq.style.top = ((7 - r) * SQ_PX) + "px";
    if (f === 0) {{
      const rk = document.createElement("span");
      rk.className = "coord-rank";
      rk.textContent = String(r + 1);
      sq.appendChild(rk);
    }}
    if (r === 0) {{
      const fl = document.createElement("span");
      fl.className = "coord-file";
      fl.textContent = files[f];
      sq.appendChild(fl);
    }}
    boardEl.appendChild(sq);
  }}
}}

// 2. Place initial 32 persistent piece DOM nodes
const pieceEls = {{}};
for (const p of INITIAL_PIECES) {{
  const el = document.createElement("div");
  el.className = "piece";
  el.id = p.id;
  el.innerHTML = `<svg viewBox="0 0 45 45">${{PIECE_SVGS[p.code]}}</svg>`;
  const pos = sqToXY(p.sq);
  gsap.set(el, {{ x: pos.x, y: pos.y, opacity: 1, scale: 1 }});
  boardEl.appendChild(el);
  pieceEls[p.id] = el;
}}

// 3. Build deterministic paused GSAP timeline
const tl = gsap.timeline({{ paused: true }});

// Intro entrance
tl.from("#board-wrap", {{ opacity: 0, scale: 0.96, duration: 0.7, ease: "power3.out" }}, 0);
tl.from("#hud", {{ opacity: 0, x: 30, duration: 0.7, ease: "power3.out" }}, 0.12);

const hlFrom = document.getElementById("hl-from");
const hlTo = document.getElementById("hl-to");
const checkRing = document.getElementById("check-ring");
const evalWhite = document.getElementById("eval-white");

for (let i = 0; i < EVENTS.length; i++) {{
  const ev = EVENTS[i];
  const t = INTRO_S + i * PLY_S;
  const fPos = sqToXY(ev.from_sq);
  const tPos = sqToXY(ev.to_sq);

  // Move piece smoothly
  tl.to(pieceEls[ev.moving_id], {{
    x: tPos.x,
    y: tPos.y,
    duration: 0.22,
    ease: "power2.inOut",
  }}, t);

  // Castling rook slide
  if (ev.rook_slide) {{
    const rPos = sqToXY(ev.rook_slide.to_sq);
    tl.to(pieceEls[ev.rook_slide.id], {{
      x: rPos.x,
      y: rPos.y,
      duration: 0.22,
      ease: "power2.inOut",
    }}, t);
  }}

  // Fade out captured piece
  if (ev.captured_id) {{
    tl.to(pieceEls[ev.captured_id], {{
      opacity: 0,
      scale: 0.35,
      duration: 0.14,
      ease: "power2.in",
    }}, t + 0.09);
  }}

  // Last-move highlights
  tl.set(hlFrom, {{ x: fPos.x, y: fPos.y, opacity: 1 }}, t);
  tl.set(hlTo, {{ x: tPos.x, y: tPos.y, opacity: 1 }}, t);

  // Check highlight
  if (ev.is_check && ev.check_king_sq >= 0) {{
    const kPos = sqToXY(ev.check_king_sq);
    tl.set(checkRing, {{ x: kPos.x, y: kPos.y, opacity: 1 }}, t + 0.1);
  }} else {{
    tl.set(checkRing, {{ opacity: 0 }}, t);
  }}

  // Eval bar smooth glide (clamped sigmoid of cp_white)
  const cp = ev.cp_white;
  const pct = Math.max(4, Math.min(96, 50 + 46 * Math.tanh(cp / 420)));
  tl.to(evalWhite, {{ height: pct.toFixed(1) + "%", duration: 0.24, ease: "power2.out" }}, t);
}}

// Checkmate overlay finale
const mateT = INTRO_S + EVENTS.length * PLY_S + 0.15;
tl.to("#mate-banner", {{ opacity: 1, duration: 0.45, ease: "power2.out" }}, mateT);
tl.from(".mate-card", {{ scale: 0.85, duration: 0.45, ease: "back.out(1.6)" }}, mateT);

// Hold to exact total_duration
tl.to({{}}, {{ duration: 0.01 }}, {total_duration});

// Deterministic HUD updater driven purely by tl.time()
const liveSanEl = document.getElementById("live-san");
const moverLabelEl = document.getElementById("mover-label");
const evalTextEl = document.getElementById("eval-text");
const wdlTextEl = document.getElementById("wdl-text");
const wdlW = document.getElementById("wdl-w");
const wdlD = document.getElementById("wdl-d");
const wdlL = document.getElementById("wdl-l");
const plyCounterEl = document.getElementById("ply-counter");
const moveGridEl = document.getElementById("move-grid");
const cardW = document.getElementById("card-white");
const cardB = document.getElementById("card-black");

let lastIdx = -999;
function syncHUD() {{
  const t = tl.time();
  let idx = -1;
  if (t >= INTRO_S) {{
    idx = Math.min(EVENTS.length - 1, Math.floor((t - INTRO_S) / PLY_S));
  }}
  if (idx === lastIdx) return;
  lastIdx = idx;

  if (idx < 0) {{
    liveSanEl.textContent = "Start";
    moverLabelEl.textContent = "Opening";
    evalTextEl.textContent = "+0.2";
    wdlTextEl.textContent = "W 29% · D 46% · L 25%";
    wdlW.style.width = "29%"; wdlD.style.width = "46%"; wdlL.style.width = "25%";
    plyCounterEl.textContent = "Move 0 / 30";
    moveGridEl.innerHTML = "";
    cardW.classList.add("active-white");
    cardB.classList.remove("active-black");
    return;
  }}

  const ev = EVENTS[idx];
  const moveNum = Math.floor(idx / 2) + 1;
  const isWhiteMove = (idx % 2 === 0);
  liveSanEl.textContent = `${{moveNum}}${{isWhiteMove ? "." : "..."}} ${{ev.san}}`;
  liveSanEl.style.color = isWhiteMove ? "#38bdf8" : "#fbbf24";
  moverLabelEl.textContent = isWhiteMove ? "ChessTransformer-9.2M" : "Stockfish 17.1 (2400)";

  cardW.classList.toggle("active-white", isWhiteMove);
  cardB.classList.toggle("active-black", !isWhiteMove);

  const cp = ev.cp_white;
  if (idx === EVENTS.length - 1) {{
    evalTextEl.textContent = "#";
  }} else {{
    const pawns = (cp / 100).toFixed(1);
    evalTextEl.textContent = (cp >= 0 ? "+" : "") + pawns;
  }}

  const [w, d, l] = ev.wdl_white;
  const wp = Math.round(w * 100), dp = Math.round(d * 100), lp = Math.max(0, 100 - wp - dp);
  wdlTextEl.textContent = `W ${{wp}}% · D ${{dp}}% · L ${{lp}}%`;
  wdlW.style.width = wp + "%";
  wdlD.style.width = dp + "%";
  wdlL.style.width = lp + "%";
  plyCounterEl.textContent = `Move ${{moveNum}} / 30`;

  // Render move pairs (keep latest 30 pairs cleanly in 3-col grid)
  let html = "";
  for (let m = 0; m <= idx; m += 2) {{
    const mn = (m >> 1) + 1;
    const wSan = EVENTS[m].san;
    const bSan = (m + 1 <= idx) ? EVENTS[m + 1].san : "";
    const isCur = (m === idx || m + 1 === idx);
    html += `<div class="m-row${{isCur ? " cur" : ""}}"><span class="m-num">${{mn}}.</span><span>${{wSan}} ${{bSan}}</span></div>`;
  }}
  moveGridEl.innerHTML = html;
}}

tl.eventCallback("onUpdate", syncHUD);
syncHUD();

window.__timelines = window.__timelines || {{}};
window.__timelines["root"] = tl;
</script>
</body>
</html>
"""
    out_html = os.path.join(out_dir, "index.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)

    # Synthesize crisp wooden chess move / capture / check / checkmate SFX track
    import wave
    import numpy as np

    sr = 44100
    n_samples = int((total_duration + 0.2) * sr)
    audio = np.zeros(n_samples, dtype=np.float32)

    def add_wood_click(t_sec: float, freq: float = 340.0, amp: float = 0.42, dur: float = 0.055):
        i0 = int(t_sec * sr)
        n = int(dur * sr)
        if i0 < 0 or i0 + n >= n_samples:
            return
        t = np.arange(n, dtype=np.float32) / sr
        env = np.exp(-t * 65.0)
        rng = np.random.default_rng(int(t_sec * 1000))
        click = (0.65 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2.1 * t) + 0.25 * rng.normal(0, 1, n)) * env
        audio[i0 : i0 + n] += amp * click

    def add_chime(t_sec: float, freqs=(523.25, 659.25, 783.99), amp: float = 0.22, dur: float = 0.85):
        i0 = int(t_sec * sr)
        n = int(dur * sr)
        if i0 < 0 or i0 + n >= n_samples:
            return
        t = np.arange(n, dtype=np.float32) / sr
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 3.8)
        sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        audio[i0 : i0 + n] += amp * sig * env

    for i, ev in enumerate(events):
        t_hit = intro_s + i * ply_s + 0.19
        if ev["captured_id"]:
            add_wood_click(t_hit, freq=220.0, amp=0.58, dur=0.075)
            add_wood_click(t_hit + 0.012, freq=480.0, amp=0.25, dur=0.04)
        else:
            add_wood_click(t_hit, freq=360.0 if (i % 2 == 0) else 300.0, amp=0.40, dur=0.05)
        if ev["is_check"] and i < len(events) - 1:
            add_chime(t_hit + 0.02, freqs=(659.25, 880.0), amp=0.18, dur=0.22)

    # Victory chord on checkmate
    mate_t = intro_s + len(events) * ply_s + 0.15
    add_chime(mate_t, freqs=(523.25, 659.25, 783.99, 1046.5), amp=0.30, dur=1.6)

    pcm = np.clip(audio, -0.95, 0.95)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    wav_path = os.path.join(out_dir, "sfx.wav")
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    # Inject audio tag inside #root
    html = html.replace(
        '  <div class="eval-col">',
        f'  <audio src="./sfx.wav" data-start="0" data-duration="{total_duration}" data-has-audio="true" data-volume="0.9"></audio>\n  <div class="eval-col">',
        1,
    )
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[hyperframes] Wrote {out_html} + {wav_path} ({len(events)} plies, {total_duration}s @ 60fps)", flush=True)


if __name__ == "__main__":
    main()
