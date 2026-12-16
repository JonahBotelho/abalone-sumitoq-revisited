"""Helpers for the required native search extension on this branch."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Optional

from .game.board import BLACK, WHITE, DIRECTION_INDEX, DIRECTIONS, ORDERED_VALID_POSITIONS, POSITION_INDEX, Move

try:
    from . import _native as _native_ext
except ImportError:
    _native_ext = None


def is_available() -> bool:
    """Return whether the compiled native extension is importable."""
    return _native_ext is not None


def missing_extension_message(build_command: Optional[str] = None) -> str:
    """Return a short user-facing message for the missing native engine."""
    if build_command is None:
        build_command = "python3 setup.py build_ext --inplace"
    return (
        "Native engine not built for this branch.\n"
        f"Build it first: `{build_command}`\n"
        "If that fails on Windows, install MSVC Build Tools and retry."
    )


def require_available():
    """Raise a helpful runtime error when the compiled extension is missing."""
    if _native_ext is None:
        raise RuntimeError(missing_extension_message())
    return _native_ext


def preflight_or_exit(build_command: Optional[str] = None) -> None:
    """Exit early with short build instructions when the native engine is missing."""
    if is_available():
        return
    raise SystemExit(missing_extension_message(build_command))


def _encode_board_cells(board) -> bytes:
    return bytes(map(board.cells.__getitem__, ORDERED_VALID_POSITIONS))


@lru_cache(maxsize=4096)
def _canonical_move(marble_indexes: tuple, direction_index: int) -> Move:
    """A move's immutable geometry is shared by every board on which it occurs."""
    marbles = tuple(ORDERED_VALID_POSITIONS[index] for index in marble_indexes)
    return Move.from_canonical(marbles, DIRECTIONS[direction_index])


def _decode_move(payload) -> Optional[Move]:
    if payload is None:
        return None
    marble_indexes, direction_index = payload
    return _canonical_move(tuple(marble_indexes), direction_index)


def _encode_move(move: Optional[object]):
    if move is None:
        return None
    marble_indexes = tuple(POSITION_INDEX[pos] for pos in move.marbles)
    return marble_indexes, DIRECTION_INDEX[move.direction]


def generate_legal_moves(board, player: int):
    """Return native-generated legal moves."""
    native_ext = require_available()
    return [
        _canonical_move(*payload)
        for payload in native_ext.generate_legal_moves(_encode_board_cells(board), int(player))
    ]


def evaluate_weighted(board, player: int, ordered_weights: Iterable[float]):
    """Return a native weighted evaluation."""
    native_ext = require_available()
    return float(
        native_ext.evaluate_weighted(
            _encode_board_cells(board),
            int(board.score[BLACK]),
            int(board.score[WHITE]),
            int(player),
            tuple(float(weight) for weight in ordered_weights),
        )
    )


def _search_weighted_via(
    entrypoint_name: str,
    board,
    player: int,
    ordered_weights: Iterable[float],
    *,
    depth: int,
    max_quiescence_depth: int,
    time_budget_ms,
    remaining_game_moves,
    tie_break: str,
    avoid_move: Optional[object],
    root_candidate_limit: int,
    check_immediate_win: bool,
):
    """Run a named native weighted-search entrypoint and normalize its payload."""
    native_ext = require_available()
    entrypoint = getattr(native_ext, entrypoint_name)

    args = (
        _encode_board_cells(board),
        int(board.score[BLACK]),
        int(board.score[WHITE]),
        int(player),
        tuple(float(weight) for weight in ordered_weights),
        int(depth),
        int(max_quiescence_depth),
        time_budget_ms,
        remaining_game_moves,
        str(tie_break),
        _encode_move(avoid_move),
        int(root_candidate_limit),
    )
    # Raw comparisons can load a baseline extension predating the optional flag.
    if check_immediate_win:
        args += (True,)
    result = entrypoint(*args)
    result["move"] = _decode_move(result.get("move"))
    raw_candidates = result.get("root_candidates") or []
    result["root_candidates"] = [
        {
            "move": _decode_move(candidate.get("move")),
            "score": float(candidate.get("score", 0.0)),
            "depth": int(candidate.get("depth", 0)),
        }
        for candidate in raw_candidates
    ]
    return result


def search_weighted(
    board,
    player: int,
    ordered_weights: Iterable[float],
    *,
    depth: int,
    max_quiescence_depth: int,
    time_budget_ms,
    remaining_game_moves,
    tie_break: str,
    avoid_move: Optional[object],
    root_candidate_limit: int,
    check_immediate_win: bool = False,
):
    """Run the native weighted search."""
    return _search_weighted_via(
        "search_weighted",
        board,
        player,
        ordered_weights,
        depth=depth,
        max_quiescence_depth=max_quiescence_depth,
        time_budget_ms=time_budget_ms,
        remaining_game_moves=remaining_game_moves,
        tie_break=tie_break,
        avoid_move=avoid_move,
        root_candidate_limit=root_candidate_limit,
        check_immediate_win=check_immediate_win,
    )


def _search_weighted_serial(
    board,
    player: int,
    ordered_weights: Iterable[float],
    *,
    depth: int,
    max_quiescence_depth: int,
    time_budget_ms,
    remaining_game_moves,
    tie_break: str,
    avoid_move: Optional[object],
    root_candidate_limit: int,
    check_immediate_win: bool = False,
):
    """Run the internal serial native search reference path."""
    return _search_weighted_via(
        "_search_weighted_serial",
        board,
        player,
        ordered_weights,
        depth=depth,
        max_quiescence_depth=max_quiescence_depth,
        time_budget_ms=time_budget_ms,
        remaining_game_moves=remaining_game_moves,
        tie_break=tie_break,
        avoid_move=avoid_move,
        root_candidate_limit=root_candidate_limit,
        check_immediate_win=check_immediate_win,
    )
