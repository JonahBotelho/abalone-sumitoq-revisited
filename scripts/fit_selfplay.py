"""Fit an evaluation from local self-play and test it on unseen, color-swapped starts.

Only this offline experiment requires NumPy and SciPy. It never edits the registry.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abalone.ai.heuristics import FEATURE_ORDER
from abalone.ai.minimax import TERMINAL_SCORE
from abalone.ai.registry import get_agent, get_agent_weights
from abalone.eval.runner import ROOT_THREADS_ENV, run_game_session
from abalone.game.board import BLACK, WHITE, Board, pos_to_str
from abalone.game.config import GameConfig, MODE_AVA, MODE_HVA, VALID_LAYOUTS
from abalone.game.session import GameSession
from abalone.native import evaluate_weighted, generate_legal_moves, preflight_or_exit

# Evaluate the engine itself, including features that have overlapping effects.
UNIT_WEIGHTS = [tuple(float(i == j) for i in FEATURE_ORDER) for j in FEATURE_ORDER]


def samples(job):
    args, layout, seed, anchor = job
    game = run_game_session(
        args.agent, args.agent, args.depth, layout, args.move_time_s, args.max_moves, seed,
        agent_weight_overrides={args.agent: anchor},
    )
    scores = [entry["search"]["score"] * (1 if entry["player"] == BLACK else -1)
              for entry in game.move_history]
    rows = []
    # Average successive scores to reduce the side-to-move effect. Exclude
    # random openings, positions close to adjudication and forced wins.
    for ply in range(3, len(scores) - 10):
        left, right = scores[ply:ply + 2]
        if max(abs(left), abs(right)) >= TERMINAL_SCORE or any(
                not entry["search"]["completed_depth"] for entry in game.move_history[ply:ply + 2]):
            continue
        board = game.move_history[ply]["snapshot"]
        features = [evaluate_weighted(board, BLACK, unit) for unit in UNIT_WEIGHTS]
        rows.append((features, (left + right) / 2))
    return rows


def fit(rows, anchor, mix):
    import numpy as np
    from scipy.optimize import least_squares

    features, targets = map(np.asarray, zip(*rows))
    baseline = np.array([anchor[key] for key in FEATURE_ORDER])
    # Regularize in units appropriate to each feature's scale.
    scales = np.array([15000, 250, 180, 170, 220, 170, 200, 60, 120])

    def residual(delta):
        error = features @ (baseline + delta * scales) - targets
        return np.r_[error / 5000, 2 * delta]

    result = least_squares(residual, np.zeros_like(scales, dtype=float), loss="soft_l1", f_scale=1.5)
    fitted = baseline + result.x * scales
    if not result.success or fitted[0] <= 0:
        raise RuntimeError("No usable fit. Supply more games or change the anchor.")
    # Keep the material unit fixed so search margins remain comparable.
    normalized = np.rint(fitted * baseline[0] / fitted[0])
    blended = np.rint(baseline + mix * (normalized - baseline))
    blended[0] = baseline[0]
    return dict(zip(FEATURE_ORDER, blended.tolist()))


def held_out_openings(layout, training, pairs, validation_seed):
    board = Board()
    board.setup_layout(layout)
    moves = generate_legal_moves(board, BLACK)
    used = {random.Random(seed).randrange(len(moves)) for seed in training}
    unseen = [move for i, move in enumerate(moves) if i not in used]
    if pairs > len(unseen):
        raise ValueError(f"{layout} has only {len(unseen)} unseen first moves")
    random.Random(validation_seed).shuffle(unseen)
    return unseen[:pairs]


def validate(job):
    args, layout, opening, anchor, candidate, side = job
    # Supply the same legal first move for both colors, then hand both sides
    # to the engine. This bypasses random openings and the interactive book.
    game = GameSession(config=GameConfig(
        mode=MODE_HVA, human_side=BLACK, board_layout=layout, ai_depth=args.depth, max_moves=args.max_moves,
        black_ai_id=args.agent, white_ai_id=args.agent,
        player1_time_per_turn_s=args.move_time_s, player2_time_per_turn_s=args.move_time_s,
    ))
    game.reset()
    result = game.apply_human_move({
        "marbles": [pos_to_str(pos) for pos in opening.marbles],
        "direction": list(opening.direction),
    })
    if "error" in result:
        raise RuntimeError(result["error"])
    game.configure({"mode": MODE_AVA})
    while not game.status()["game_over"]:
        game.agent_weight_overrides[args.agent] = candidate if game.current_player == side else anchor
        result = game.apply_agent_move()
        if "error" in result:
            raise RuntimeError(result["error"])
    # A tied capture score is a draw regardless of machine speed.
    margin = game.board.score[side] - game.board.score[WHITE if side == BLACK else BLACK]
    return "win" if margin > 0 else "loss" if margin < 0 else "draw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", default="tournament-belgian-3")
    parser.add_argument("--weights", type=Path, help="Optional starting weights as a JSON object")
    parser.add_argument("--depth", type=int, help="Depth cap for training and validation (default preset)")
    parser.add_argument("--move-time-s", type=int, default=0,
                        help="Seconds per move, or 0 for fixed depth. Set a time limit for deep searches.")
    parser.add_argument("--workers", type=int, default=1, help="Native search workers per game")
    parser.add_argument("--max-moves", type=int, default=80)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--validation-seed", type=int, default=1901)
    parser.add_argument("--games-per-layout", type=int, default=10)
    parser.add_argument("--validation-pairs", type=int, default=8, help="Held-out opening pairs per layout")
    parser.add_argument("--mix", type=float, default=0.25, help="Fraction of the fitted change to try")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    try:
        agent = get_agent(args.agent)
    except ValueError as exc:
        parser.error(str(exc))
    if args.depth is None:
        args.depth = agent.default_depth
    if min(args.depth, args.jobs, args.workers, args.games_per_layout) < 1 or args.max_moves < 14:
        parser.error("Use positive depth, games, workers and jobs, and at least 14 plies.")
    if not 0 <= args.move_time_s <= (2**31 - 1) // 1000:
        parser.error("Supply a nonnegative time limit that fits in signed 32-bit milliseconds.")
    if args.validation_pairs < 0 or not 0 < args.mix <= 1:
        parser.error("Use nonnegative validation pairs and a mix in (0, 1].")
    try:
        import scipy.optimize
    except ImportError:
        parser.error("Install NumPy and SciPy for this offline fit.")
    preflight_or_exit()
    os.environ[ROOT_THREADS_ENV] = str(args.workers)
    anchor = get_agent_weights(args.agent)
    if args.weights:
        try:
            anchor = json.loads(args.weights.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if (not isinstance(anchor, dict) or set(anchor) != set(FEATURE_ORDER)
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in anchor.values())
                or anchor["marble"] <= 0):
            parser.error("Supply nine finite feature weights with a positive marble value.")
    training = range(args.seed, args.seed + args.games_per_layout)
    try:
        validation = {layout: held_out_openings(layout, training, args.validation_pairs, args.validation_seed)
                      for layout in sorted(VALID_LAYOUTS)}
    except ValueError as exc:
        parser.error(str(exc))
    jobs = [(args, layout, seed, anchor) for layout in validation for seed in training]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for i, game in enumerate(pool.map(samples, jobs), 1):
            rows.extend(game)
            print(f"Training game {i}/{len(jobs)}", file=sys.stderr, flush=True)
        if not rows:
            parser.error("No nonterminal positions to fit.")
        candidate = fit(rows, anchor, args.mix)
        results = {}
        for layout, openings in validation.items():
            matches = [(args, layout, move, anchor, candidate, side) for move in openings for side in (BLACK, WHITE)]
            outcomes = list(pool.map(validate, matches))
            results[layout] = {key: outcomes.count(key) for key in ("win", "draw", "loss")}
            print(layout, results[layout], file=sys.stderr, flush=True)
    print(json.dumps({"agent": args.agent, "depth": args.depth, "move_time_s": args.move_time_s,
                      "workers": args.workers, "samples": len(rows), "anchor": anchor,
                      "candidate": candidate, "validation": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
