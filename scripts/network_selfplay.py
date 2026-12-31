"""Play self-play games and save positions for training the evaluation network.

Each worker plays whole games on one thread at a fixed depth and saves, for every quiet position,
the 61 cells, the side to move, the capture scores, the search score from the mover's view, the ply
and, once the game ends, the mover's result. Positions where the chosen move ejects a marble, or
that follow an ejection, are skipped, as are randomized moves. Only this offline tool requires NumPy.

Games between equal copies of a strong engine drift toward draws, which teach little. Half of the
games therefore start from random openings. With --starts, the others start from positions of
earlier runs with a few random moves played, some with one or two marbles removed from one side.
A start more than 2.5 marbles from equal is drawn again.

Usage: python scripts/network_selfplay.py OUT_DIR [--starts DATA_DIR ...] [--depth 8] [--hours 3]
       [--jobs 18] [--preset tournament-belgian-3] [--max-plies 140] [--seed-base N] [--no-network]
"""
import argparse
import glob
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUTS = ("standard", "belgian_daisy", "german_daisy")
SEARCH_NNUE = 4096
_state = {}


def init_worker(preset, use_network, starts):
    os.environ["ABALONE_NATIVE_ROOT_THREADS"] = "1"
    sys.path.insert(0, ROOT)
    from abalone import _native
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.ai.registry import get_agent
    agent = get_agent(preset)
    _state["agent"] = agent
    _state["weights"] = [agent.evaluator.weights[n] for n in FEATURE_ORDER]
    features = _native._set_search_features(0)
    _native._set_search_features(features if use_network else features & ~SEARCH_NNUE)
    _state["starts"] = np.load(starts, mmap_mode="r") if starts else None


def search(board, player, depth, avoid=None):
    from abalone import native
    agent = _state["agent"]
    return native.search_weighted(
        board, player, _state["weights"], depth=depth, max_quiescence_depth=agent.max_quiescence_depth,
        time_budget_ms=None, remaining_game_moves=None, tie_break=agent.tie_break,
        avoid_move=avoid, root_candidate_limit=0)


def start_position(rng):
    """Returns a board and the side to move, or None if the start is decided already."""
    from abalone import native
    from abalone.game.board import BLACK, WHITE, ORDERED_VALID_POSITIONS, Board
    board = Board()
    starts = _state["starts"]
    if starts is None or rng.random() < 0.5:
        board.setup_layout(rng.choice(LAYOUTS))
        player = BLACK
        random_moves = rng.randint(2, 14)
    else:
        board.setup_layout("standard")
        cells = [int(value) for value in starts[rng.randrange(len(starts))]]
        if rng.random() < 0.4:
            side = rng.choice((BLACK, WHITE))
            marbles = [index for index, value in enumerate(cells) if value == side]
            for index in rng.sample(marbles, min(rng.randint(1, 2), max(0, len(marbles) - 10))):
                cells[index] = 0
        for position, value in zip(ORDERED_VALID_POSITIONS, cells):
            board.cells[position] = value
        board.score = {BLACK: 14 - cells.count(WHITE), WHITE: 14 - cells.count(BLACK)}
        player = rng.choice((BLACK, WHITE))
        random_moves = rng.randint(2, 6)
    for _ in range(random_moves):
        board.apply_move(rng.choice(native.generate_legal_moves(board, player)), player)
        player = WHITE if player == BLACK else BLACK
        if max(board.score.values()) >= 6:
            return None
    limit = 2.5 * _state["agent"].evaluator.weights["marble"]
    return (board, player) if abs(search(board, player, 5)["score"]) < limit else None


def play(job):
    from abalone import native
    from abalone.game.board import BLACK, WHITE, ORDERED_VALID_POSITIONS

    seed, depth, max_plies = job
    rng = random.Random(seed)
    start = None
    while start is None:
        start = start_position(rng)
    board, player = start
    plies = 0
    history = {}
    rows = []
    previous_capture = False
    while plies < max_plies and max(board.score.values()) < 6:
        key = player, board.to_compact_token()
        result = search(board, player, depth, history.get(key))
        move = result["move"]
        if move is None:
            break
        chosen_random = plies < 60 and rng.random() < (0.1 if plies < 24 else 0.04)
        if chosen_random:
            move = rng.choice(native.generate_legal_moves(board, player))
        history[key] = move
        before_scores = dict(board.score)
        cells = bytes(board.cells[p] for p in ORDERED_VALID_POSITIONS)
        stm = player
        board.apply_move(move, player)
        captured = board.score != before_scores
        if not captured and not previous_capture and not chosen_random and abs(result["score"]) < 1e8:
            rows.append((cells, stm, before_scores[BLACK], before_scores[WHITE], result["score"], plies))
        previous_capture = captured
        player = WHITE if player == BLACK else BLACK
        plies += 1
    margin = board.score[BLACK] - board.score[WHITE]
    black_result = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
    return black_result, [row + (black_result if row[1] == BLACK else 1.0 - black_result,) for row in rows]


def save(out_dir, index, rows):
    cells = np.frombuffer(b"".join(r[0] for r in rows), dtype=np.uint8).reshape(-1, 61)
    np.savez_compressed(
        os.path.join(out_dir, f"chunk_{index:05d}.npz"),
        cells=cells,
        stm=np.array([r[1] for r in rows], dtype=np.uint8),
        black_score=np.array([r[2] for r in rows], dtype=np.uint8),
        white_score=np.array([r[3] for r in rows], dtype=np.uint8),
        score=np.array([r[4] for r in rows], dtype=np.float32),
        ply=np.array([r[5] for r in rows], dtype=np.int16),
        result=np.array([r[6] for r in rows], dtype=np.float32),
    )


def sample_starts(dirs, path, per_file=20000):
    """Writes the distinct positions the workers draw starts from."""
    rng = np.random.default_rng(0)
    parts = []
    for file in sorted(f for d in dirs for f in glob.glob(os.path.join(d, "chunk_*.npz"))):
        cells = np.load(file)["cells"]
        parts.append(cells[rng.choice(len(cells), min(per_file, len(cells)), replace=False)])
    if not parts:
        raise SystemExit("--starts found no chunks")
    np.save(path, np.unique(np.concatenate(parts), axis=0))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--preset", default="tournament-belgian-3")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--jobs", type=int, default=18)
    parser.add_argument("--max-plies", type=int, default=140)
    parser.add_argument("--starts", nargs="*", default=[], help="data directories of earlier runs")
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=50000)
    parser.add_argument("--no-network", action="store_true", help="search with the plain weighted evaluation")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    start = time.time()
    deadline = start + args.hours * 3600
    starts = sample_starts(args.starts, os.path.join(args.out_dir, "starts.npy")) if args.starts else None
    jobs = ((args.seed_base + i, args.depth, args.max_plies) for i in range(10 ** 8))
    pending = []
    index = len([f for f in os.listdir(args.out_dir) if f.startswith("chunk_")])
    games = positions = 0
    results = {0.0: 0, 0.5: 0, 1.0: 0}
    with Pool(args.jobs, initializer=init_worker, initargs=(args.preset, not args.no_network, starts)) as pool:
        for black_result, rows in pool.imap_unordered(play, jobs, chunksize=1):
            games += 1
            positions += len(rows)
            pending.extend(rows)
            results[black_result] += 1
            if len(pending) >= args.chunk:
                save(args.out_dir, index, pending)
                index += 1
                pending = []
                rate = positions / (time.time() - start)
                print(f"{time.strftime('%H:%M:%S')} games={games} positions={positions} rate={rate:.0f}/s "
                      f"black W/D/L={results[1.0]}/{results[0.5]}/{results[0.0]}", flush=True)
            if time.time() > deadline:
                pool.terminate()
                break
    if pending:
        save(args.out_dir, index, pending)
    print(f"done games={games} positions={positions} seconds={time.time() - start:.0f}", flush=True)


if __name__ == "__main__":
    main()
