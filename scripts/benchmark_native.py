"""Replay the same positions against separate native builds and time openings."""

import argparse
import importlib
import json
import os
from pathlib import Path
import random
from statistics import geometric_mean, median
import subprocess
import sys
from time import perf_counter
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


PRESETS = {
    "standard": "tournament-standard",
    "belgian_daisy": "tournament-belgian-1",
    "german_daisy": "tournament-german-1",
}


def load_engine(build):
    import abalone

    package_dir = (build / "abalone").resolve()
    abalone.__path__.insert(0, str(package_dir))
    extension = importlib.import_module("abalone._native")
    if Path(extension.__file__).resolve().parent != package_dir:
        raise RuntimeError(f"Expected extension in {package_dir}, loaded {extension.__file__}")
    print(f"Loaded {extension.__file__}", file=sys.stderr)


def generate_corpus():
    from abalone.game.board import BLACK, WHITE, Board
    from abalone.native import generate_legal_moves

    for layout in PRESETS:
        for seed in range(8):
            rng = random.Random(seed)
            board = Board()
            board.setup_layout(layout)
            player = BLACK
            history = []
            for ply in range(40):
                legal = generate_legal_moves(board, player)
                if not legal or min(board.marble_count(BLACK), board.marble_count(WHITE)) <= 8:
                    raise RuntimeError(f"Game ended during corpus generation: {layout}, {seed}, {ply}")
                if any(not board.is_legal_move(move, player) for move in legal):
                    raise RuntimeError(f"Illegal native move: {layout}, {seed}, {ply}")
                yield {
                    "layout": layout,
                    "seed": seed,
                    "ply": ply,
                    "board": board.to_compact_token(),
                    "player": player,
                    "history": list(history),
                }
                move = rng.choice(legal)
                history.append(move.to_notation())
                board.apply_move(move, player)
                player = WHITE if player == BLACK else BLACK


def search(board, player, preset, depth, *, remaining=None, budget=None):
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.native import search_weighted
    from abalone.players.registry import get_agent

    agent = get_agent(preset)
    weights = [agent.evaluator.weights[name] for name in FEATURE_ORDER]
    return search_weighted(
        board, player, weights, depth=depth,
        max_quiescence_depth=agent.max_quiescence_depth,
        time_budget_ms=budget, remaining_game_moves=remaining,
        tie_break=agent.tie_break, avoid_move=None, root_candidate_limit=0,
    )


def result_fields(result):
    move = result["move"]
    return {
        "move": move.to_notation() if move else None,
        "score": result["score"],
        "completed_depth": result["completed_depth"],
        "timed_out": result["timed_out"],
    }


def replay(corpus):
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.game.board import Board
    from abalone.native import evaluate_weighted, generate_legal_moves

    one_hot_weights = [
        [float(index == active) for index in range(len(FEATURE_ORDER))]
        for active in range(len(FEATURE_ORDER))
    ]
    for position in corpus:
        board = Board.from_compact_token(position["board"])
        player = position["player"]
        layout = position["layout"]
        ply = position["ply"]
        seed = position["seed"]
        row = {
            "layout": layout,
            "seed": seed,
            "ply": ply,
            "moves": [move.to_notation() for move in generate_legal_moves(board, player)],
            "features": [evaluate_weighted(board, player, weights) for weights in one_hot_weights],
        }
        if seed < 7 and ply in (0, 11, 22, 33):
            depth = 2 + (seed + ply) % 3
            row["search"] = result_fields(search(board, player, PRESETS[layout], depth))
        if seed < 3 and ply in (16, 32):
            depth = 5 + (ply == 32)
            row["deep_search"] = result_fields(search(
                board, player, PRESETS[layout], depth,
                remaining=depth + 1 if seed % 2 else None,
            ))
        yield row


def benchmark(args):
    from abalone.game.board import BLACK, WHITE, Board
    from abalone.native import generate_legal_moves

    for layout in args.layouts:
        board = Board()
        board.setup_layout(layout)
        player = BLACK
        remaining = None
        if args.reply:
            opening = random.Random(7).choice(generate_legal_moves(board, BLACK))
            board.apply_move(opening, BLACK)
            player = WHITE
            remaining = None if layout == "standard" else 79
        for depth in args.depths:
            started = perf_counter()
            result = search(board, player, PRESETS[layout], depth,
                            remaining=remaining, budget=args.budget_ms)
            yield {
                "layout": layout,
                "preset": PRESETS[layout],
                "reply": args.reply,
                "requested_depth": depth,
                "elapsed_ms": (perf_counter() - started) * 1000,
                "nodes": result["nodes"],
                **result_fields(result),
            }


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def write_rows(rows, path):
    if path is None:
        for row in rows:
            print(json.dumps(row))
        return
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def compare_replays(before, after):
    reference = read_rows(before)
    candidate = read_rows(after)
    if len(reference) != len(candidate):
        print(f"Replay length differs: {len(reference)} vs {len(candidate)}", file=sys.stderr)
        return 1
    mismatches = [
        (index, [field for field in old.keys() | new.keys() if old.get(field) != new.get(field)])
        for index, (old, new) in enumerate(zip(reference, candidate), start=1)
        if old != new
    ]
    for index, fields in mismatches[:10]:
        print(f"Row {index}: {', '.join(sorted(fields))}", file=sys.stderr)
    print(f"{len(reference)} positions, {len(mismatches)} mismatches")
    return int(bool(mismatches))


def timing_subprocess(engine, args, *, depths):
    command = [
        sys.executable, str(Path(__file__).resolve()), "--engine", str(engine),
        "--workers", str(args.workers), "time", "--layouts", *args.layouts,
        "--depths", *map(str, depths),
    ]
    if args.budget_ms is not None:
        command.extend(("--budget-ms", str(args.budget_ms)))
    output = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True).stdout
    return [json.loads(line) for line in output.splitlines()]


def paired_timings(args):
    engines = (args.baseline, args.engine)
    for engine in engines:
        timing_subprocess(engine, args, depths=[min(4, min(args.depths))])
    for batch in range(1, args.batches + 1):
        ratios = {}
        for pair in range(1, args.pairs + 1):
            order = (0, 1) if (batch + pair) % 2 == 0 else (1, 0)
            results = [None, None]
            for index in order:
                results[index] = timing_subprocess(engines[index], args, depths=args.depths)
            for before, after in zip(*results, strict=True):
                case = (before["layout"], before["requested_depth"])
                complete = all(
                    row["completed_depth"] == case[1] and not row["timed_out"]
                    for row in (before, after)
                )
                if complete:
                    for key in ("move", "score"):
                        if before[key] != after[key]:
                            raise RuntimeError(f"{case} {key} differs: {before[key]} vs {after[key]}")
                    ratios.setdefault(case, []).append(before["elapsed_ms"] / after["elapsed_ms"])
                yield {
                    "batch": batch, "pair": pair, "baseline_first": order[0] == 0,
                    "baseline": before, "candidate": after,
                }
        medians = [median(values) for values in ratios.values()]
        for (layout, depth), values in ratios.items():
            print(f"Batch {batch}, {layout}, depth {depth}: {median(values):.2f}x "
                  f"({len(values)}/{args.pairs} completed pairs)", file=sys.stderr)
        if medians:
            print(f"Batch {batch} geometric mean: {geometric_mean(medians):.2f}x", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="Directory passed to build_ext --build-lib")
    parser.add_argument("--workers", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    corpus = commands.add_parser("corpus")
    corpus.add_argument("output", type=Path)
    parity = commands.add_parser("replay")
    parity.add_argument("corpus", type=Path)
    parity.add_argument("output", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    timing = commands.add_parser("time")
    timing.add_argument("--reply", action="store_true")
    pairs = commands.add_parser("paired")
    pairs.add_argument("--baseline", type=Path, required=True)
    pairs.add_argument("--pairs", type=int, default=5)
    pairs.add_argument("--batches", type=int, default=2)
    for command in (timing, pairs):
        command.add_argument("--layouts", nargs="+", choices=PRESETS, default=list(PRESETS))
        command.add_argument("--depths", type=int, nargs="+", required=True)
        command.add_argument("--budget-ms", type=int)
        command.add_argument("--output", type=Path)
    tests = commands.add_parser("test")
    tests.add_argument("--pattern", default="test*.py")
    args = parser.parse_args()

    if args.command == "compare":
        return compare_replays(args.before, args.after)
    if args.engine is None:
        parser.error("--engine is required for this command")
    if args.command == "paired":
        write_rows(paired_timings(args), args.output)
        return 0
    os.environ["ABALONE_NATIVE_ROOT_THREADS"] = str(args.workers)
    load_engine(args.engine)
    if args.command == "corpus":
        write_rows(generate_corpus(), args.output)
    elif args.command == "replay":
        write_rows(replay(read_rows(args.corpus)), args.output)
    elif args.command == "time":
        write_rows(benchmark(args), args.output)
    else:
        suite = unittest.defaultTestLoader.discover(
            start_dir=str(REPO_ROOT / "tests"),
            pattern=args.pattern,
            top_level_dir=str(REPO_ROOT),
        )
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
