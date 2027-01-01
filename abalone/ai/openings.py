"""Verified first moves and replies for interactive play. Benchmarks bypass the book."""

from functools import lru_cache
import json
import math
from pathlib import Path

from ..game.board import BLACK, WHITE, ORDERED_VALID_POSITIONS, Board, Move
from ..game.config import MAX_SEARCH_DEPTH
from ..native import generate_legal_moves
from .heuristics import FEATURE_ORDER
from .network import network_fingerprint
from .types import AgentDefinition, ResolvedAgentConfig

BOOK_PATH = Path(__file__).resolve().parents[1] / "static" / "opening-book.json"


def position_key(board: Board, player: int) -> str:
    """Use the same exact, unrotated cell order as the WebAssembly binding."""
    cells = "".join(str(board.cells[pos]) for pos in ORDERED_VALID_POSITIONS)
    return f"{player}:{board.score[BLACK]}:{board.score[WHITE]}:{cells}"


def book_settings(agent: AgentDefinition, depth: int) -> dict:
    weights = [agent.evaluator.weights[key] for key in FEATURE_ORDER]
    return {
        "version": 2,
        "agent_id": agent.id,
        "weights": weights,
        "network": network_fingerprint(weights),
        "tie_break": agent.tie_break,
        "max_quiescence_depth": agent.max_quiescence_depth,
        "depth": depth,
    }


@lru_cache(maxsize=1)
def load_book() -> dict:
    try:
        book = json.loads(BOOK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return book if isinstance(book, dict) else {}


def read_entry(entries: dict, board: Board, player: int) -> tuple[Move, float] | None:
    """Check a stored score and resolve the move against the engine's legal list."""
    entry = entries.get(position_key(board, player))
    if not isinstance(entry, dict) or type(entry.get("score")) not in (int, float):
        return None
    try:
        score = float(entry["score"])
    except OverflowError:
        return None
    if not math.isfinite(score):
        return None
    for move in generate_legal_moves(board, player):
        if move.to_notation() == entry.get("move"):
            return move, score
    return None


def lookup_opening(
    board: Board, player: int, agent: AgentDefinition, config: ResolvedAgentConfig,
) -> tuple[Move, float, int] | None:
    """Return a legal move, its offline score and completed depth, or a cache miss."""
    if (config.opening_seed is not None or config.avoid_move is not None or config.root_candidate_limit
            or config.analysis_evaluator_id is not None
            or config.depth < agent.default_depth):
        return None
    book = load_book()
    settings = book.get("settings")
    if not isinstance(settings, dict) or settings.get("agent_id") != agent.id:
        return None
    depth = settings.get("depth")
    if (type(depth) is not int or not 22 <= depth <= MAX_SEARCH_DEPTH
            or config.tie_break != agent.tie_break or config.max_quiescence_depth != agent.max_quiescence_depth
            or not getattr(agent.evaluator, "weights", None) or settings != book_settings(agent, depth)):
        return None
    entries = book.get("entries")
    if not isinstance(entries, dict):
        return None
    hit = read_entry(entries, board, player)
    if hit is None:
        return None
    # An entry can be searched deeper than the rest of the book.
    depth = entries[position_key(board, player)].get("depth", depth)
    if type(depth) is not int or not settings["depth"] <= depth <= MAX_SEARCH_DEPTH:
        return None
    # A clocked search rarely gets as deep as the book, whatever depth it asks for.
    if config.time_budget_ms is None and config.depth > depth:
        return None
    # The book was searched without a move limit. Even a full tactical line
    # must end before the session's limit can affect the result.
    if config.remaining_game_moves is not None and config.remaining_game_moves <= depth + config.max_quiescence_depth:
        return None
    return (*hit, depth)
