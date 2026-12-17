"""Play self-play games and save positions for training the evaluation network.

Each worker plays whole games on one thread at a fixed depth and saves, for every quiet position,
the 61 cells, the side to move, the capture scores, the search score and the weighted evaluation
without the network (both from the mover's view), the ply and, once the game ends, the mover's
result. Positions where the chosen move ejects a marble, or that follow an ejection, are skipped,
as are randomized moves. Only this offline tool requires NumPy.

Usage: python scripts/network_selfplay.py OUT_DIR [--depth 8] [--hours 3.5] [--jobs 18]
       [--preset tournament-belgian-3] [--max-plies 160] [--random-prob 0.1] [--seed-base N]
       [--no-network]
"""
import argparse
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


def init_worker(preset, use_network):
    os.environ["ABALONE_NATIVE_ROOT_THREADS"] = "1"
    sys.path.insert(0, ROOT)
    from abalone import _native
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.ai.registry import get_agent
    agent = get_agent(preset)
    _state["agent"] = agent
    _state["weights"] = [agent.evaluator.weights[n] for n in FEATURE_ORDER]
    features = _native._set_search_features(0)
    _state["search_features"] = features if use_network else features & ~SEARCH_NNUE
    _state["static_features"] = features & ~SEARCH_NNUE
    _native._set_search_features(_state["search_features"])


def play(job):
    from abalone import _native, native
    from abalone.game.board import BLACK, WHITE, ORDERED_VALID_POSITIONS, Board

    seed, depth, max_plies, random_prob = job
    rng = random.Random(seed)
    agent, weights = _state["agent"], _state["weights"]
    layout = LAYOUTS[seed % 3]
    board = Board()
    board.setup_layout(layout)
    player = BLACK
    plies = 0
    for _ in range(rng.randint(2, 10)):
        board.apply_move(rng.choice(native.generate_legal_moves(board, player)), player)
        player = WHITE if player == BLACK else BLACK
        plies += 1
    history = {}
    rows = []
    previous_capture = False
    while plies < max_plies and max(board.score.values()) < 6:
        key = player, board.to_compact_token()
        result = native.search_weighted(
            board, player, weights, depth=depth, max_quiescence_depth=agent.max_quiescence_depth,
            time_budget_ms=None, remaining_game_moves=None, tie_break=agent.tie_break,
            avoid_move=history.get(key), root_candidate_limit=0)
        move = result["move"]
        if move is None:
            break
        if plies < 24 and rng.random() < random_prob:
            move = rng.choice(native.generate_legal_moves(board, player))
            chosen_random = True
        else:
            chosen_random = False
        history[key] = move
        before_scores = dict(board.score)
        cells = bytes(board.cells[p] for p in ORDERED_VALID_POSITIONS)
        stm = player
        # The network learns a correction to the plain weighted evaluation.
        _native._set_search_features(_state["static_features"])
        static = native.evaluate_weighted(board, player, weights)
        _native._set_search_features(_state["search_features"])
        board.apply_move(move, player)
        captured = board.score != before_scores
        if not captured and not previous_capture and not chosen_random and abs(result["score"]) < 1e8:
            rows.append((cells, stm, before_scores[BLACK], before_scores[WHITE], result["score"], static, plies))
        previous_capture = captured
        player = WHITE if player == BLACK else BLACK
        plies += 1
    margin = board.score[BLACK] - board.score[WHITE]
    black_result = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
    out = []
    for cells, stm, bs, ws, score, static, ply in rows:
        res = black_result if stm == BLACK else 1.0 - black_result
        out.append((cells, stm, bs, ws, score, static, ply, res))
    return layout, plies, out


def save(out_dir, index, rows):
    cells = np.frombuffer(b"".join(r[0] for r in rows), dtype=np.uint8).reshape(-1, 61)
    np.savez_compressed(
        os.path.join(out_dir, f"chunk_{index:05d}.npz"),
        cells=cells,
        stm=np.array([r[1] for r in rows], dtype=np.uint8),
        black_score=np.array([r[2] for r in rows], dtype=np.uint8),
        white_score=np.array([r[3] for r in rows], dtype=np.uint8),
        score=np.array([r[4] for r in rows], dtype=np.float32),
        static=np.array([r[5] for r in rows], dtype=np.float32),
        ply=np.array([r[6] for r in rows], dtype=np.int16),
        result=np.array([r[7] for r in rows], dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--preset", default="tournament-belgian-3")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--jobs", type=int, default=18)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--random-prob", type=float, default=0.1)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=50000)
    parser.add_argument("--no-network", action="store_true", help="search with the plain weighted evaluation")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    start = time.time()
    deadline = start + args.hours * 3600
    jobs = ((args.seed_base + i, args.depth, args.max_plies, args.random_prob) for i in range(10 ** 8))
    pending = []
    index = len([f for f in os.listdir(args.out_dir) if f.startswith("chunk_")])
    games = positions = 0
    results = {0.0: 0, 0.5: 0, 1.0: 0}
    with Pool(args.jobs, initializer=init_worker, initargs=(args.preset, not args.no_network)) as pool:
        for layout, plies, rows in pool.imap_unordered(play, jobs, chunksize=1):
            games += 1
            positions += len(rows)
            pending.extend(rows)
            for r in rows[:1]:
                results[r[7] if r[1] == 1 else 1.0 - r[7]] += 1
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
