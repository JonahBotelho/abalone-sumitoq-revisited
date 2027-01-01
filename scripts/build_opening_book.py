"""Precompute interactive openings with the shared C engine, saving each finished search."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abalone.ai.minimax import search_best_move
from abalone.ai.openings import BOOK_PATH, book_settings, position_key, read_entry
from abalone.ai.registry import get_agent
from abalone.ai.types import AgentConfig
from abalone.game.board import BLACK, WHITE, Board
from abalone.game.config import MAX_SEARCH_DEPTH, VALID_LAYOUTS
from abalone.native import generate_legal_moves, preflight_or_exit

AGENT_ID = "tournament-belgian-3"


def opening_positions(roots_only=False, continuations=None):
    """Emit all roots first so a partial build covers each layout."""
    for layout in sorted(VALID_LAYOUTS):
        board = Board()
        board.setup_layout(layout)
        yield layout, board, BLACK
    if roots_only:
        return
    for layout in sorted(VALID_LAYOUTS):
        board = Board()
        board.setup_layout(layout)
        for move in generate_legal_moves(board, BLACK):
            child = board.copy()
            child.apply_move(move, BLACK)
            yield f"{layout} {move.to_notation()}", child, WHITE
    if continuations is not None:
        yield from black_continuations(continuations)


def black_continuations(continuations):
    # As Black the engine plays just one first move per layout. Cover every
    # human reply on that branch before spending time on less likely lines.
    for layout, board, player in opening_positions(roots_only=True):
        hit = read_entry(continuations, board, player)
        if hit is None:
            continue
        opening, _ = hit
        board.apply_move(opening, BLACK)
        for reply in generate_legal_moves(board, WHITE):
            child = board.copy()
            child.apply_move(reply, WHITE)
            yield f"{layout} {opening.to_notation()} {reply.to_notation()}", child, BLACK


def _start_worker(jobs):
    # Each search already has a coordinator and a native helper pool.
    helpers = max(1, (os.cpu_count() or 1) // jobs - 1)
    os.environ["ABALONE_NATIVE_ROOT_THREADS"] = str(helpers)


def _search(position, config):
    label, board, player = position
    start = perf_counter()
    result = search_best_move(board, player, get_agent(AGENT_ID), config)
    elapsed = perf_counter() - start
    if not result.timed_out and (result.move is None or not board.is_legal_move(result.move, player)):
        raise RuntimeError(f"Invalid engine move for {label}")
    return label, position_key(board, player), result, elapsed


def _deepen(position, entry, floor, limit, budget_ms):
    """Search two plies deeper at a time on the kept table. Return the last finished depth."""
    label, board, player = position
    deadline = perf_counter() + budget_ms / 1000
    depth = entry.get("depth", floor)
    while depth + 2 <= limit:
        left = int((deadline - perf_counter()) * 1000)
        if left < 1:
            break
        _, _, result, _ = _search(position, AgentConfig(depth=depth + 2, time_budget_ms=left))
        if result.timed_out or result.completed_depth != depth + 2:
            break
        depth += 2
        entry = {"move": result.move.to_notation(), "score": result.score, "depth": depth}
    return label, position_key(board, player), entry


def deepen_book(path, book, limit, budget_ms, pool):
    """Opening moves first, as they decide which replies follow. Then the shallowest entries."""
    entries, floor = book["entries"], book["settings"]["depth"]
    follows_black = book.get("covered_plies", 0) >= 3
    finished = set()
    for roots_only in (True, False):
        positions = {position_key(*item[1:]): item
                     for item in opening_positions(roots_only, entries if follows_black else None)}
        if follows_black and not roots_only:
            # Replies to an opening move that is no longer played are out of reach.
            for key in entries.keys() - positions.keys():
                del entries[key]
        # A reply to a new opening move has no entry yet. Its first search is the common depth.
        todo = [(entries.get(key, {"depth": floor - 2}), item) for key, item in positions.items()
                if key not in finished and (key in entries or follows_black)]
        todo.sort(key=lambda pair: pair[0].get("depth", floor))
        if pool is None:
            done = (_deepen(item, entry, floor, limit, budget_ms) for entry, item in todo)
        else:
            done = (future.result() for future in as_completed(
                [pool.submit(_deepen, item, entry, floor, limit, budget_ms) for entry, item in todo]))
        for label, key, entry in done:
            print(f"{label:<32} depth {entry.get('depth', floor)}", flush=True)
            finished.add(key)
            if "move" in entry and entry != entries.get(key):
                entries[key] = entry
                write_book(path, book)
    return len(positions.keys() - entries.keys()) if follows_black else 0


def finished_searches(positions, entries, config, pool):
    pending = (item for item in positions if not read_entry(entries, item[1], item[2]))
    if pool is None:
        for item in pending:
            yield _search(item, config)
        return
    futures = [pool.submit(_search, item, config) for item in pending]
    for future in as_completed(futures):
        yield future.result()


def write_book(path: Path, book: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(book, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=range(22, MAX_SEARCH_DEPTH + 1), default=25)
    parser.add_argument("--budget-ms", type=int, default=60000, help="Time limit per position")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent positions sharing available CPU threads")
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument("--roots-only", action="store_true", help="Build only Black's three first moves")
    coverage.add_argument("--extend-black", action="store_true",
                          help="Also cover Black's second turn after every reply to its book opening")
    parser.add_argument("--output", type=Path, default=BOOK_PATH)
    parser.add_argument("--deepen", action="store_true",
                        help="Search the finished book in --output on to --depth, for up to --budget-ms per position")
    parser.add_argument("--resume", action="store_true", help="Reuse completed searches with matching settings")
    args = parser.parse_args()
    if not 1 <= args.budget_ms <= 2**31 - 1:
        parser.error("--budget-ms must be positive and fit in a signed 32-bit integer")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    preflight_or_exit()
    agent = get_agent(AGENT_ID)
    settings = book_settings(agent, args.depth)
    book = {"settings": settings, "entries": {}}
    if args.deepen and not args.output.exists():
        parser.error("--deepen needs a finished book in --output.")
    if args.resume or args.deepen:
        if args.output.exists():
            book = json.loads(args.output.read_text(encoding="utf-8"))
        if args.deepen and isinstance(book, dict) and isinstance(book.get("settings"), dict):
            settings = book_settings(agent, book["settings"].get("depth"))
        if not isinstance(book, dict) or book.get("settings") != settings or not isinstance(book.get("entries"), dict):
            parser.error("Output does not match this preset and depth. Choose a new --output.")
        if args.deepen and args.depth <= settings["depth"]:
            parser.error(f"--deepen needs a --depth above {settings['depth']}.")
    entries = book["entries"]
    config = AgentConfig(depth=args.depth, time_budget_ms=args.budget_ms)
    missed = 0
    phases = [opening_positions(args.roots_only)]
    if args.extend_black:
        # Evaluate this generator only after the root moves have been saved.
        phases.append(black_continuations(entries))
    executor = nullcontext() if args.jobs == 1 else ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker, initargs=(args.jobs,),
    )
    with executor as pool:
        if args.deepen:
            missed = deepen_book(args.output, book, args.depth, args.budget_ms, pool)
            if missed:
                parser.exit(1, f"{missed} positions without an entry. Repeat with a larger --budget-ms.\n")
            return
        for positions in phases:
            for label, key, result, elapsed in finished_searches(positions, entries, config, pool):
                print(f"{label:<32} depth {result.completed_depth} in {elapsed:.2f}s "
                      f"({result.nodes:,} nodes)", flush=True)
                if result.timed_out or result.completed_depth != args.depth:
                    missed += 1
                    continue
                entries[key] = {"move": result.move.to_notation(), "score": result.score}
                write_book(args.output, book)
    print(f"{len(entries)} positions in {args.output}")
    if missed:
        parser.exit(1, f"{missed} unfinished searches. Retry with --resume and a larger --budget-ms.\n")
    plies = 1 if args.roots_only else 3 if args.extend_black else 2
    book["covered_plies"] = max(book.get("covered_plies", 0), plies)
    write_book(args.output, book)


if __name__ == "__main__":
    main()
