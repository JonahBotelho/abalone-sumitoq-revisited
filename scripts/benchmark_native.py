"""Compare native builds, run paired games and time native or Wasm searches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
from statistics import geometric_mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


PRESETS = {
    "standard": "tournament-standard",
    "belgian_daisy": "tournament-belgian-1",
    "german_daisy": "tournament-german-1",
}


def check_core():
    """Exercise the shared C code with debug checks, independently of the installed extension."""
    from setuptools._distutils.ccompiler import new_compiler

    compiler = new_compiler()
    msvc = compiler.compiler_type == "msvc"
    core = REPO_ROOT / "abalone" / "_native_src"
    sources = [core / name for name in ("tables.c", "movegen.c", "eval.c", "search.c")]
    sources.append(REPO_ROOT / "tests" / "native_invariants.c")
    with TemporaryDirectory(prefix="abalone-check-") as temp:
        objects = compiler.compile(
            [str(path) for path in sources], output_dir=temp, include_dirs=[str(core)],
            extra_postargs=["/O2", "/UNDEBUG", "/MD"] if msvc else ["-O2", "-UNDEBUG", "-pthread"],
        )
        binary = str(Path(temp) / "native_invariants")
        compiler.link_executable(objects, binary, extra_postargs=[] if msvc else ["-pthread", "-lm"])
        subprocess.run([compiler.executable_filename(binary)], check=True)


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


def read_weights(path):
    """Support frozen vectors, even when the registry has changed between builds."""
    if path is None:
        return None
    from abalone.ai.heuristics import FEATURE_ORDER

    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(obj, dict) or set(obj) != set(FEATURE_ORDER)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in obj.values())):
        raise ValueError(f"Expected a finite value for every feature in {path}")
    return [obj[key] for key in FEATURE_ORDER]


def search(board, player, preset, depth, *, remaining=None, budget=None, weights=None, avoid=None):
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.native import search_weighted
    from abalone.ai.registry import get_agent

    agent = get_agent(preset)
    if weights is None:
        weights = [agent.evaluator.weights[name] for name in FEATURE_ORDER]
    return search_weighted(
        board, player, weights, depth=depth,
        max_quiescence_depth=agent.max_quiescence_depth,
        time_budget_ms=budget, remaining_game_moves=remaining,
        tie_break=agent.tie_break, avoid_move=avoid, root_candidate_limit=0,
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


def timing_positions(args):
    from abalone.game.board import BLACK, WHITE, Board
    from abalone.native import generate_legal_moves

    if args.positions:
        for row in read_rows(args.positions):
            if row["layout"] in args.layouts:
                yield row["layout"], Board.from_compact_token(row["board"]), row["player"], row["ply"]
        return

    for layout in args.layouts:
        board = Board()
        board.setup_layout(layout)
        if args.reply:
            opening = random.Random(7).choice(generate_legal_moves(board, BLACK))
            board.apply_move(opening, BLACK)
        yield layout, board, WHITE if args.reply else BLACK, int(args.reply)


def timing_cases(args):
    for layout, board, player, ply in timing_positions(args):
        preset = args.preset or PRESETS[layout]
        remaining = args.max_moves
        if remaining is not None:
            remaining -= ply
            if remaining < 1:
                raise ValueError(f"--max-moves leaves no moves at ply {ply}")
        elif args.reply and layout != "standard":
            remaining = 79
        for depth in args.depths:
            yield board, player, {
                "layout": layout,
                "preset": preset,
                "reply": args.reply,
                "ply": ply,
                "remaining_game_moves": remaining,
                "requested_depth": depth,
            }


def benchmark_wasm(args, weights):
    """Use the same Node harness and binary interface as the Wasm parity tests."""
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.ai.registry import get_agent
    from abalone.game.board import BLACK, WHITE
    from abalone.native import _decode_move, _encode_board_cells

    positions = list(timing_cases(args))
    cases = []
    for board, player, fields in positions:
        agent = get_agent(fields["preset"])
        cases.append(dict(
            op="search", cells=list(_encode_board_cells(board)), player=player,
            black_score=board.score[BLACK], white_score=board.score[WHITE],
            weights=weights or [agent.evaluator.weights[key] for key in FEATURE_ORDER],
            depth=fields["requested_depth"], time_budget_ms=args.budget_ms,
            remaining_game_moves=fields["remaining_game_moves"],
            max_quiescence_depth=agent.max_quiescence_depth, tie_break=agent.tie_break,
        ))
    # Initialize the worker pool and JIT before starting the measured batch.
    warmup = [dict(case, depth=min(6, case["depth"]), time_budget_ms=None) for case in cases[:4]]
    command = ["node", str(REPO_ROOT / "tests" / "wasm_parity.mjs"),
               "--mode", args.wasm, "--directory", str(args.engine)]
    data = subprocess.run(command, input=json.dumps({"cases": warmup + cases}),
                          stdout=subprocess.PIPE, check=True, text=True)
    results = json.loads(data.stdout)["results"][len(warmup):]
    for (board, player, fields), result in zip(positions, results, strict=True):
        move = result["move"]
        if move:
            result["move"] = _decode_move((move["marbles"], move["dir_idx"]))
            if not board.is_legal_move(result["move"], player):
                raise RuntimeError(f"Illegal Wasm move in {fields}")
        yield {**fields, "wasm": args.wasm, "elapsed_ms": result["elapsed_ms"],
               "nodes": result["nodes"], **result_fields(result)}


def benchmark(args):
    weights = read_weights(args.weights)
    if args.wasm:
        yield from benchmark_wasm(args, weights)
        return
    for board, player, fields in timing_cases(args):
        started = perf_counter()
        result = search(board, player, fields["preset"], fields["requested_depth"],
                        remaining=fields["remaining_game_moves"], budget=args.budget_ms, weights=weights)
        yield {**fields, "elapsed_ms": (perf_counter() - started) * 1000,
               "nodes": result["nodes"], **result_fields(result)}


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
            stream.flush()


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


def timing_subprocess(engine, args, *, depths, weights):
    command = [
        sys.executable, str(Path(__file__).resolve()), "--engine", str(engine),
        "--workers", str(args.workers), "time", "--layouts", *args.layouts,
        "--depths", *map(str, depths),
    ]
    if args.budget_ms is not None:
        command.extend(("--budget-ms", str(args.budget_ms)))
    if args.wasm:
        command.extend(("--wasm", args.wasm))
    if args.preset:
        command.extend(("--preset", args.preset))
    if weights:
        command.extend(("--weights", str(weights)))
    if args.max_moves is not None:
        command.extend(("--max-moves", str(args.max_moves)))
    if args.reply:
        command.append("--reply")
    if args.positions:
        command.extend(("--positions", str(args.positions)))
    output = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True).stdout
    return [json.loads(line) for line in output.splitlines()]


def paired_timings(args):
    engines = (args.baseline, args.engine)
    weights = (args.baseline_weights or args.weights, args.weights)
    for engine, vector in zip(engines, weights):
        timing_subprocess(engine, args, depths=[min(4, min(args.depths))], weights=vector)
    for batch in range(1, args.batches + 1):
        ratios = {}
        depths = {}
        totals = {}
        for pair in range(1, args.pairs + 1):
            order = (0, 1) if (batch + pair) % 2 == 0 else (1, 0)
            results = [None, None]
            for index in order:
                results[index] = timing_subprocess(engines[index], args, depths=args.depths, weights=weights[index])
            for before, after in zip(*results, strict=True):
                case = (before["layout"], before["requested_depth"])
                totals[case] = totals.get(case, 0) + 1
                complete = all(
                    row["completed_depth"] == case[1] and not row["timed_out"]
                    for row in (before, after)
                )
                if args.budget_ms is not None:
                    # Timed workers share a table, so even two runs of the same binary
                    # can choose different moves. Count incomplete searches as well.
                    depths.setdefault(case, []).append((before["completed_depth"], after["completed_depth"]))
                elif complete and weights[0] == weights[1]:
                    for key in ("move", "score", "nodes"):
                        if before[key] != after[key]:
                            raise RuntimeError(f"{case} {key} differs: {before[key]} vs {after[key]}")
                if complete:
                    ratios.setdefault(case, []).append(before["elapsed_ms"] / after["elapsed_ms"])
                yield {
                    "batch": batch, "pair": pair, "baseline_first": order[0] == 0,
                    "baseline": before, "candidate": after,
                }
        for (layout, depth), values in depths.items():
            old, new = zip(*values)
            print(f"Batch {batch}, {layout}, cap {depth}, {args.budget_ms} ms: "
                  f"median completed depth {median(old):g} -> {median(new):g}, "
                  f"cap reached {old.count(depth)}/{len(old)} -> {new.count(depth)}/{len(new)}",
                  file=sys.stderr)
        medians = [median(values) for values in ratios.values()]
        for (layout, depth), values in ratios.items():
            print(f"Batch {batch}, {layout}, depth {depth}: {median(values):.2f}x "
                  f"({len(values)}/{totals[layout, depth]} completed pairs)", file=sys.stderr)
        if medians:
            print(f"Batch {batch} geometric mean: {geometric_mean(medians):.2f}x", file=sys.stderr)


def timed_turn(board, player, preset, depth, remaining, budget, weights, avoid):
    # Measure inside each process to exclude IPC and process startup.
    start = perf_counter()
    result = search(board, player, preset, min(remaining, depth), remaining=remaining,
                    budget=budget, weights=weights, avoid=avoid)
    return result["move"], result["completed_depth"], (perf_counter() - start) * 1000


def play_pair(args, pools, weights, layout, seed):
    from abalone.game.board import BLACK, WHITE, Board
    from abalone.native import generate_legal_moves

    start = Board()
    start.setup_layout(layout)
    randomizer = random.Random(seed)
    history = {}
    opening = []
    for ply in range(args.opening_plies):
        side = BLACK if ply % 2 == 0 else WHITE
        move = randomizer.choice(generate_legal_moves(start, side))
        history[side, start.to_compact_token()] = move
        opening.append(move.to_notation())
        start.apply_move(move, side)

    for candidate in (BLACK, WHITE):
        board = start.copy()
        previous = history.copy()
        clocks = [0.0, 0.0]
        depths = [[], []]
        moves = []
        for ply in range(args.opening_plies, args.max_moves):
            side = BLACK if ply % 2 == 0 else WHITE
            index = int(side == candidate)
            key = side, board.to_compact_token()
            move, depth, elapsed = pools[index].submit(
                timed_turn, board, side, args.preset, args.depth, args.max_moves - ply,
                args.budget_ms, weights[index], previous.get(key),
            ).result()
            if move is None or not board.is_legal_move(move, side):
                raise RuntimeError(f"Illegal move at {layout} seed {seed} ply {ply}")
            previous[key] = move
            moves.append(move.to_notation())
            clocks[index] += elapsed
            depths[index].append(depth)
            board.apply_move(move, side)
            if board.score[side] >= 6:
                break
        opponent = WHITE if candidate == BLACK else BLACK
        yield {
            "layout": layout, "seed": seed, "candidate_side": candidate,
            "opening": opening, "moves": moves,
            "candidate_captures": board.score[candidate], "baseline_captures": board.score[opponent],
            "baseline_ms": clocks[0], "candidate_ms": clocks[1],
            "baseline_depths": depths[0], "candidate_depths": depths[1],
        }


def matches(args):
    # Each build owns its extension and thread pool. Only the side to move runs.
    options = dict(max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=load_engine)
    weights = read_weights(args.baseline_weights), read_weights(args.weights)
    totals = {layout: [0, 0, 0] for layout in args.layouts}
    with (ProcessPoolExecutor(initargs=(args.baseline,), **options) as baseline,
          ProcessPoolExecutor(initargs=(args.engine,), **options) as candidate):
        for seed in range(args.seed, args.seed + args.pairs):
            for layout in args.layouts:
                for row in play_pair(args, (baseline, candidate), weights, layout, seed):
                    margin = row["candidate_captures"] - row["baseline_captures"]
                    totals[layout][0 if margin > 0 else 2 if margin < 0 else 1] += 1
                    yield row
            print(f"Finished seed {seed}, candidate wins/draws/losses {totals}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="Native build directory, or bundle directory with --wasm")
    parser.add_argument("--workers", type=int, default=4, help="Native root worker setting (1 for serial)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-core", help="Compile and check 50,000 positions with C assertions enabled")
    corpus = commands.add_parser("corpus")
    corpus.add_argument("output", type=Path)
    parity = commands.add_parser("replay")
    parity.add_argument("corpus", type=Path)
    parity.add_argument("output", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    timing = commands.add_parser("time")
    pairs = commands.add_parser("paired")
    pairs.add_argument("--baseline", type=Path, required=True)
    pairs.add_argument("--batches", type=int, default=2)
    match = commands.add_parser("match", help="Play both colors against a separate native build")
    match.add_argument("--baseline", type=Path, required=True)
    match.add_argument("--seed", type=int, default=5401)
    match.add_argument("--opening-plies", type=int, choices=range(1, 4), default=3)
    match.add_argument("--depth", type=int, default=25)
    for command in (pairs, match):
        command.add_argument("--pairs", type=int, default=5)
        command.add_argument("--baseline-weights", type=Path, help="Frozen baseline feature weights in JSON")
    for command in (timing, pairs, match):
        command.add_argument("--layouts", nargs="+", choices=PRESETS, default=list(PRESETS))
        command.add_argument("--preset", default="tournament-belgian-3" if command is match else None,
                             help="Use the same registered agent on every layout")
        command.add_argument("--weights", type=Path, help="Override registered weights with a JSON object")
        command.add_argument("--max-moves", type=int, default=80 if command is match else None,
                             help="Game length in plies including the seeded moves")
        command.add_argument("--budget-ms", type=int, required=command is match)
        command.add_argument("--output", type=Path)
    for command in (timing, pairs):
        command.add_argument("--wasm", choices=("mt", "st"),
                             help="Use Node. Point --engine and --baseline at Wasm bundle directories.")
        source = command.add_mutually_exclusive_group()
        source.add_argument("--reply", action="store_true", help="Search White's reply to a seeded move")
        source.add_argument("--positions", type=Path, help="Search a JSONL corpus of positions instead of starts")
        command.add_argument("--depths", type=int, nargs="+", required=True)
    tests = commands.add_parser("test")
    tests.add_argument("--pattern", default="test*.py")
    args = parser.parse_args()

    if args.command == "check-core":
        check_core()
        return 0
    if args.command in ("paired", "match") and args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.command in ("paired", "time") and min(args.depths) < 1:
        parser.error("--depths must be positive")
    if (args.command in ("paired", "time", "match") and args.budget_ms is not None
            and not 0 <= args.budget_ms <= 2**31 - 1):
        parser.error("--budget-ms must be non-negative and fit in a signed 32-bit integer")
    if args.command == "match" and (args.max_moves <= args.opening_plies or args.depth < 1 or args.budget_ms < 1):
        parser.error("Use a positive depth and budget and leave moves after the opening")
    if args.command in ("time", "paired") and args.max_moves is not None and args.max_moves <= int(args.reply):
        parser.error("--max-moves must leave at least one ply to search")
    if args.command == "compare":
        return compare_replays(args.before, args.after)
    if args.engine is None:
        parser.error("--engine is required for this command")
    if args.command == "paired":
        write_rows(paired_timings(args), args.output)
        return 0
    os.environ["ABALONE_NATIVE_ROOT_THREADS"] = str(args.workers)
    if args.command != "time" or not args.wasm:
        load_engine(args.engine)
    if args.command == "corpus":
        write_rows(generate_corpus(), args.output)
    elif args.command == "replay":
        write_rows(replay(read_rows(args.corpus)), args.output)
    elif args.command == "time":
        write_rows(benchmark(args), args.output)
    elif args.command == "match":
        write_rows(matches(args), args.output)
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
