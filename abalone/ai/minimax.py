"""Native-backed deterministic minimax search."""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional

from ..game.board import BLACK, WHITE, Board, Move
from ..native import generate_legal_moves
from ..native import search_weighted as native_search_weighted
from .defaults import DEFAULT_AGENT
from .heuristics import FEATURE_ORDER
from .types import AgentConfig, AgentDefinition, resolve_agent_config


TERMINAL_SCORE = 1_000_000_000.0


@dataclass(frozen=True)
class SearchResult:
    """Search output including chosen move and diagnostic metadata."""

    move: Optional[Move]
    score: float
    nodes: int
    elapsed_ms: float
    depth: int
    completed_depth: int
    decision_source: str
    timed_out: bool
    time_budget_ms: Optional[int]
    agent_id: str
    agent_label: str
    root_candidates: Optional[List[Dict[str, object]]] = None
    analysis_evaluator_id: Optional[str] = None
    board_token_before: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        """Serialize search diagnostics for CLI/API responses."""
        notation = None if self.move is None else self.move.to_notation()
        payload = {
            "notation": notation,
            "score": self.score,
            "nodes": self.nodes,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "depth": self.depth,
            "completed_depth": self.completed_depth,
            "decision_source": self.decision_source,
            "timed_out": self.timed_out,
            "time_budget_ms": self.time_budget_ms,
            "agent_id": self.agent_id,
            "agent_label": self.agent_label,
        }
        if self.root_candidates:
            payload["root_candidates"] = list(self.root_candidates)
        if self.analysis_evaluator_id:
            payload["analysis_evaluator_id"] = self.analysis_evaluator_id
        if self.board_token_before:
            payload["board_token_before"] = self.board_token_before
        return payload


def _resolve_decision_source(
    *,
    move: Optional[Move],
    completed_depth: int,
    timed_out: bool,
    avoidance_applied: bool,
) -> str:
    """Map native search metadata onto the public decision-source strings."""
    decision_source = "search"
    if move is None:
        decision_source = "search"
    elif completed_depth == 0 and not timed_out:
        decision_source = "fallback"
    elif timed_out and completed_depth == 0:
        decision_source = "timeout_fallback_partial"
    elif timed_out:
        decision_source = "timeout_partial"
    if avoidance_applied and decision_source == "search":
        decision_source = "repeat_avoidance"
    return decision_source


def _normalize_root_candidates(raw_candidates, limit: int):
    """Normalize native root-candidate payloads to the public response shape."""
    if limit <= 0 or not raw_candidates:
        return None
    root_candidates = [
        {
            "notation": candidate["move"].to_notation(),
            "score": round(float(candidate["score"]), 6),
            "depth": int(candidate["depth"]),
        }
        for candidate in raw_candidates
        if candidate.get("move") is not None
    ]
    if not root_candidates:
        return None
    return sorted(
        root_candidates,
        key=lambda item: (-float(item["score"]), str(item["notation"])),
    )[:limit]


def _opponent(player: int) -> int:
    """Return the opposing color constant."""
    return WHITE if player == BLACK else BLACK


def _prefer_by_tie_break(tie_break: str, candidate: Move, incumbent: Optional[Move]) -> bool:
    """Resolve equal-valued moves using the configured deterministic tie-break."""
    if incumbent is None:
        return True
    if tie_break == "lexicographic":
        return candidate.ordering_key < incumbent.ordering_key
    return False


def _immediate_terminal_root_result(
    board: Board,
    player: int,
    resolved_agent: AgentDefinition,
    resolved_config,
) -> Optional[SearchResult]:
    """Short-circuit when a legal root move wins the game immediately."""
    opponent = _opponent(player)
    if board.score[player] < 5 and board.marble_count(opponent) > 9:
        return None

    start = time.perf_counter()
    winning_moves: List[Move] = []
    for move in generate_legal_moves(board, player):
        child = board.copy()
        child.apply_move(move, player)
        if child.score[player] >= 6 or child.marble_count(opponent) <= 8:
            winning_moves.append(move)

    if not winning_moves:
        return None

    best_move = winning_moves[0]
    for move in winning_moves[1:]:
        if _prefer_by_tie_break(resolved_config.tie_break, move, best_move):
            best_move = move

    root_candidates = None
    if resolved_config.root_candidate_limit > 0:
        root_candidates = [
            {
                "notation": move.to_notation(),
                "score": TERMINAL_SCORE,
                "depth": 1,
            }
            for move in sorted(winning_moves, key=lambda move: move.ordering_key)[
                : resolved_config.root_candidate_limit
            ]
        ]

    return SearchResult(
        move=best_move,
        score=TERMINAL_SCORE,
        nodes=0,
        elapsed_ms=(time.perf_counter() - start) * 1000.0,
        depth=resolved_config.depth,
        completed_depth=1,
        decision_source="search",
        timed_out=False,
        time_budget_ms=resolved_config.time_budget_ms,
        agent_id=resolved_agent.id,
        agent_label=resolved_agent.label,
        root_candidates=root_candidates,
        analysis_evaluator_id=resolved_config.analysis_evaluator_id,
        board_token_before=resolved_config.board_token_before,
    )


def search_best_move(
    board: Board,
    player: int,
    agent: Optional[AgentDefinition] = None,
    config: Optional[AgentConfig] = None,
) -> SearchResult:
    """Return best move and diagnostics for `player`."""
    resolved_agent = agent or DEFAULT_AGENT
    resolved_config = resolve_agent_config(resolved_agent, config)
    immediate_terminal_result = _immediate_terminal_root_result(board, player, resolved_agent, resolved_config)
    if immediate_terminal_result is not None:
        return immediate_terminal_result
    agent_weights = getattr(resolved_agent.evaluator, "weights", None)
    if not agent_weights:
        raise ValueError(f"AI agent '{resolved_agent.id}' evaluator must expose heuristic weights for native search.")
    return _search_best_move_native(board, player, resolved_agent, resolved_config, agent_weights)


def _search_best_move_native(
    board: Board,
    player: int,
    resolved_agent: AgentDefinition,
    resolved_config,
    agent_weights,
) -> SearchResult:
    """Run the native search path for weighted evaluators."""
    ordered_weights = tuple(float(agent_weights[key]) for key in FEATURE_ORDER)
    native_start = time.perf_counter()
    native_result = native_search_weighted(
        board,
        player,
        ordered_weights,
        depth=resolved_config.depth,
        max_quiescence_depth=resolved_config.max_quiescence_depth,
        time_budget_ms=resolved_config.time_budget_ms,
        remaining_game_moves=resolved_config.remaining_game_moves,
        tie_break=resolved_config.tie_break,
        avoid_move=resolved_config.avoid_move,
        root_candidate_limit=resolved_config.root_candidate_limit,
    )
    elapsed_ms = (time.perf_counter() - native_start) * 1000.0

    move = native_result["move"]
    completed_depth = int(native_result["completed_depth"])
    timed_out = bool(native_result["timed_out"])
    avoidance_applied = bool(native_result.get("avoidance_applied"))
    return SearchResult(
        move=move,
        score=float(native_result["score"]),
        nodes=int(native_result["nodes"]),
        elapsed_ms=elapsed_ms,
        depth=resolved_config.depth,
        completed_depth=completed_depth,
        decision_source=_resolve_decision_source(
            move=move,
            completed_depth=completed_depth,
            timed_out=timed_out,
            avoidance_applied=avoidance_applied,
        ),
        timed_out=timed_out,
        time_budget_ms=resolved_config.time_budget_ms,
        agent_id=resolved_agent.id,
        agent_label=resolved_agent.label,
        root_candidates=_normalize_root_candidates(
            native_result.get("root_candidates"),
            resolved_config.root_candidate_limit,
        ),
        analysis_evaluator_id=resolved_config.analysis_evaluator_id,
        board_token_before=resolved_config.board_token_before,
    )
