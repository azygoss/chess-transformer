"""Inference & Search engine: Searchless (1-ply) and Batched PUCT MCTS.

Supports both:
  1. Searchless mode (0-search / 1-ply): single neural network forward pass,
     masks policy logits to legal moves, returns argmax move + top-K probabilities + WDL.
  2. MCTS mode (PUCT + WDL Value Head): AlphaZero / LC0-style Monte Carlo Tree Search
     with First-Play Urgency (FPU), virtual-loss leaf batching on GPU, transposition eval cache,
     and exact terminal/draw detection (mate, stalemate, insufficient material, repetition).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_transformer.encoding import encode_board, move_to_index
from chess_transformer.model import ChessTransformer, ChessTransformerConfig


@dataclass
class EvalResult:
    """Neural evaluation of a single chess position (from side-to-move perspective)."""
    move_probs: List[Tuple[chess.Move, float]]  # sorted descending by prob
    wdl: Tuple[float, float, float]             # (Win, Draw, Loss) for side to move
    value: float                                # expected score in [-1, +1] = W - L
    cp_est: float                               # estimated centipawns for side to move


@dataclass
class SearchResult:
    best_move: chess.Move
    wdl: Tuple[float, float, float]             # (Win, Draw, Loss) for side to move
    value: float                                # in [-1, +1]
    cp_est: float
    top_moves: List[Dict]                       # [{"uci", "san", "prob", "visits", "q"}]
    nodes: int
    mode: str


class _MCTSNode:
    __slots__ = ("prior", "visits", "value_sum", "children", "is_expanded", "terminal_value", "wdl")

    def __init__(self, prior: float = 0.0):
        self.prior: float = prior
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[chess.Move, "_MCTSNode"] = {}
        self.is_expanded: bool = False
        self.terminal_value: Optional[float] = None
        self.wdl: Tuple[float, float, float] = (0.33, 0.34, 0.33)

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _terminal_value(board: chess.Board) -> Optional[float]:
    """Return exact terminal value in [-1, +1] from side-to-move perspective, or None if non-terminal."""
    if board.is_checkmate():
        return -1.0  # side to move is checkmated
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_fifty_moves()
        or board.is_repetition(3)
    ):
        return 0.0
    return None


def _cache_key(board: chess.Board) -> str:
    # First 4 FEN fields uniquely define the Markov position
    parts = board.fen().split(" ")
    return " ".join(parts[:4])


class ChessEngine:
    def __init__(
        self,
        model: ChessTransformer,
        device: str = "cuda",
        use_fp16: bool = True,
        cache_size: int = 50000,
    ):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.use_fp16 = use_fp16 and (self.device == "cuda")
        self.model = model.to(self.device).eval()
        self.cache_size = cache_size
        self._eval_cache: Dict[str, Tuple[Dict[chess.Move, float], Tuple[float, float, float], float, float]] = {}

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str, device: str = "cuda", use_ema: bool = True, use_fp16: bool = True
    ) -> "ChessEngine":
        if ckpt_path.endswith(".safetensors"):
            import os
            config_path = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "config.json")
            return cls.from_safetensors(ckpt_path, config_path, device=device, use_fp16=use_fp16)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ChessTransformerConfig.from_dict(ckpt["config"])
        model = ChessTransformer(cfg)
        state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
        model.load_state_dict(state)
        return cls(model, device=device, use_fp16=use_fp16)

    @classmethod
    def from_safetensors(
        cls, weights_path: str, config_path: str, device: str = "cuda", use_fp16: bool = True
    ) -> "ChessEngine":
        from safetensors.torch import load_file

        cfg = ChessTransformerConfig.load_json(config_path)
        model = ChessTransformer(cfg)
        model.load_state_dict(load_file(weights_path, device="cpu"))
        return cls(model, device=device, use_fp16=use_fp16)

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    @torch.no_grad()
    def evaluate_batch(
        self, boards: List[chess.Board], policy_temp: float = 1.0
    ) -> List[Tuple[Dict[chess.Move, float], Tuple[float, float, float], float, float]]:
        """Batch-evaluate boards on GPU/CPU with transposition caching."""
        results: List[Optional[Tuple]] = [None] * len(boards)
        uncached_indices: List[int] = []
        uncached_boards: List[chess.Board] = []
        uncached_keys: List[str] = []

        for i, b in enumerate(boards):
            k = _cache_key(b)
            cached = self._eval_cache.get(k)
            if cached is not None and policy_temp == 1.0:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_boards.append(b)
                uncached_keys.append(k)

        if uncached_boards:
            n = len(uncached_boards)
            b_arr = np.empty((n, 64), dtype=np.uint8)
            m_arr = np.empty((n,), dtype=np.uint8)
            for j, b in enumerate(uncached_boards):
                ba, ma = encode_board(b)
                b_arr[j] = ba
                m_arr[j] = ma

            b_t = torch.from_numpy(b_arr).to(self.device, non_blocking=True)
            m_t = torch.from_numpy(m_arr).to(self.device, non_blocking=True)

            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_logits, w_logits, cp_pred = self.model(b_t, m_t)
            else:
                p_logits, w_logits, cp_pred = self.model(b_t, m_t)

            p_logits_np = p_logits.float().cpu().numpy()
            wdl_np = F.softmax(w_logits.float(), dim=-1).cpu().numpy()
            cp_np = cp_pred.float().cpu().numpy()

            if len(self._eval_cache) > self.cache_size:
                self._eval_cache.clear()

            for j, orig_i in enumerate(uncached_indices):
                b = uncached_boards[j]
                legal_moves = list(b.legal_moves)
                if not legal_moves:
                    res = ({}, (0.0, 1.0, 0.0), 0.0, 0.0)
                else:
                    logits_row = p_logits_np[j]
                    m_indices = [move_to_index(mv, b.turn) for mv in legal_moves]
                    raw = logits_row[m_indices] / max(policy_temp, 1e-4)
                    raw = raw - np.max(raw)
                    exps = np.exp(raw)
                    probs = exps / np.sum(exps)
                    policy_dict = {mv: float(pr) for mv, pr in zip(legal_moves, probs)}

                    w, d, l = float(wdl_np[j, 0]), float(wdl_np[j, 1]), float(wdl_np[j, 2])
                    val = w - l  # in [-1, +1]
                    cp_c = float(np.clip(cp_np[j], -0.995, 0.995))
                    cp_est = 600.0 * math.atanh(cp_c)
                    res = (policy_dict, (w, d, l), val, cp_est)

                if policy_temp == 1.0:
                    self._eval_cache[uncached_keys[j]] = res
                results[orig_i] = res

        return results  # type: ignore

    def searchless(
        self, board: chess.Board, temperature: float = 0.0, top_k: int = 5
    ) -> SearchResult:
        """Pure 0-search (1-ply) neural policy move selection."""
        policy_dict, wdl, val, cp_est = self.evaluate_batch([board])[0]
        sorted_moves = sorted(policy_dict.items(), key=lambda kv: kv[1], reverse=True)

        if temperature <= 1e-6:
            best_move = sorted_moves[0][0]
        else:
            probs = np.array([p for _, p in sorted_moves], dtype=np.float64)
            logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
            logits -= np.max(logits)
            sp = np.exp(logits)
            sp /= sp.sum()
            choice = int(np.random.choice(len(sorted_moves), p=sp))
            best_move = sorted_moves[choice][0]

        top_moves = [
            {
                "uci": mv.uci(),
                "san": board.san(mv),
                "prob": round(prob, 4),
                "visits": 1 if mv == best_move else 0,
                "q": round(val, 4),
            }
            for mv, prob in sorted_moves[:top_k]
        ]
        return SearchResult(
            best_move=best_move,
            wdl=wdl,
            value=val,
            cp_est=cp_est,
            top_moves=top_moves,
            nodes=1,
            mode="searchless",
        )

    def mcts(
        self,
        board: chess.Board,
        num_simulations: int = 200,
        c_puct: float = 1.75,
        fpu_reduction: float = 0.25,
        batch_size: int = 8,
        top_k: int = 5,
    ) -> SearchResult:
        """PUCT Monte Carlo Tree Search with FPU reduction and GPU leaf batching."""
        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            _, wdl, val, cp_est = self.evaluate_batch([board])[0]
            mv = legal_moves[0]
            return SearchResult(
                best_move=mv,
                wdl=wdl,
                value=val,
                cp_est=cp_est,
                top_moves=[{"uci": mv.uci(), "san": board.san(mv), "prob": 1.0, "visits": 1, "q": round(val, 4)}],
                nodes=1,
                mode="mcts",
            )

        root = _MCTSNode(prior=1.0)
        # Expand root
        pol, wdl, val, cp_est = self.evaluate_batch([board])[0]
        root.is_expanded = True
        root.wdl = wdl
        root.visits = 1
        root.value_sum = val
        for mv, pr in pol.items():
            root.children[mv] = _MCTSNode(prior=pr)

        sims_done = 0
        virtual_loss = 1.0

        while sims_done < num_simulations:
            cur_batch = min(batch_size, num_simulations - sims_done)
            pending_paths: List[List[_MCTSNode]] = []
            pending_boards: List[chess.Board] = []
            terminal_updates: List[Tuple[List[_MCTSNode], float]] = []

            for _ in range(cur_batch):
                node = root
                sim_board = board.copy(stack=True)
                path = [node]

                # Selection
                while node.is_expanded and node.children:
                    sqrt_parent = math.sqrt(max(1, node.visits))
                    fpu_val = node.q - fpu_reduction
                    best_score = -1e9
                    best_mv = None
                    best_child = None

                    for mv, ch in node.children.items():
                        # Child Q is from child's perspective -> negate for current player!
                        q_val = (-ch.q) if ch.visits > 0 else fpu_val
                        u_val = c_puct * ch.prior * sqrt_parent / (1.0 + ch.visits)
                        score = q_val + u_val
                        if score > best_score:
                            best_score = score
                            best_mv = mv
                            best_child = ch

                    sim_board.push(best_mv)  # type: ignore
                    node = best_child        # type: ignore
                    path.append(node)

                    # Apply virtual loss so parallel selections in this batch explore distinct leaves
                    node.visits += 1
                    node.value_sum -= virtual_loss

                # Terminal check
                tv = _terminal_value(sim_board)
                if tv is not None:
                    node.terminal_value = tv
                    terminal_updates.append((path, tv))
                else:
                    pending_paths.append(path)
                    pending_boards.append(sim_board)

            # Revert virtual loss and backpropagate terminals
            for path, tv in terminal_updates:
                for n in path[1:]:
                    n.visits -= 1
                    n.value_sum += virtual_loss
                v = tv
                for n in reversed(path):
                    n.visits += 1
                    n.value_sum += v
                    v = -v

            # Batch-evaluate unexpanded leaves on GPU
            if pending_boards:
                evals = self.evaluate_batch(pending_boards)
                for path, (c_pol, c_wdl, c_val, _) in zip(pending_paths, evals):
                    for n in path[1:]:
                        n.visits -= 1
                        n.value_sum += virtual_loss
                    leaf = path[-1]
                    if not leaf.is_expanded:
                        leaf.is_expanded = True
                        leaf.wdl = c_wdl
                        for mv, pr in c_pol.items():
                            leaf.children[mv] = _MCTSNode(prior=pr)
                    v = c_val
                    for n in reversed(path):
                        n.visits += 1
                        n.value_sum += v
                        v = -v

            sims_done += cur_batch

        # Pick move with highest visit count (tie-break by Q value)
        child_items = list(root.children.items())
        child_items.sort(key=lambda kv: (kv[1].visits, -kv[1].q), reverse=True)
        best_move, best_child = child_items[0]

        root_val = -best_child.q if best_child.visits > 0 else root.q
        # Derive WDL display from root's search-backed value blended with NN WDL
        total_visits = sum(ch.visits for _, ch in child_items) or 1
        top_moves = [
            {
                "uci": mv.uci(),
                "san": board.san(mv),
                "prob": round(ch.prior, 4),
                "visits": ch.visits,
                "visit_share": round(ch.visits / total_visits, 4),
                "q": round(-ch.q if ch.visits > 0 else root.q, 4),
            }
            for mv, ch in child_items[:top_k]
        ]

        # Estimate cp from search value
        clamped_v = max(-0.995, min(0.995, root_val))
        search_cp = 600.0 * math.atanh(clamped_v)

        return SearchResult(
            best_move=best_move,
            wdl=root.wdl,
            value=root_val,
            cp_est=search_cp,
            top_moves=top_moves,
            nodes=sims_done + 1,
            mode=f"mcts({num_simulations})",
        )
