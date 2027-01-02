"""Summarize paired search timings or color-swapped games from benchmark_native.py."""

import argparse
from collections import defaultdict
import json
from math import ceil, exp, log, log10
from pathlib import Path
from random import Random
from statistics import mean, median


def interval(clusters, confidence, transform=float):
    """Resample whole positions within layout. Repeated trials stay together."""
    strata = defaultdict(list)
    for (layout, _), values in sorted(clusters.items()):
        strata[layout].append(mean(values))
    if any(len(values) < 2 for values in strata.values()):
        return None
    rng = Random(7129)
    estimates = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in strata.values()) / len(clusters)
        for _ in range(20_000)
    )
    tail = round(len(estimates) * (1 - confidence) / 2)
    return [transform(estimates[tail]), transform(estimates[-tail - 1])]


def search_stats(searches, budget):
    times = sorted(r["elapsed_ms"] for r in searches)
    data = {
        "median_ms": median(times),
        "slowest_decile_mean_ms": mean(times[-ceil(len(times) / 10):]),
        "nodes_per_second": 1000 * sum(r["nodes"] for r in searches) / sum(times),
        "mean_depth": mean(r["completed_depth"] for r in searches),
    }
    if budget is not None:
        data.update(
            depth_20=sum(r["completed_depth"] >= 20 for r in searches),
            reached_cap=sum(r["completed_depth"] == r["requested_depth"] for r in searches),
            over_1ms=sum(t > budget + 1 for t in times),
            over_100ms=sum(t > budget + 100 for t in times),
            max_overrun_ms=max(0, times[-1] - budget),
        )
    return data


def timings(rows, budget):
    groups = defaultdict(list)
    ratios = []
    for row in rows:
        a, b = row["baseline"], row["candidate"]
        if any(a[k] != b[k] for k in ("layout", "ply", "requested_depth", "preset", "remaining_game_moves")):
            raise ValueError("Mismatched search cases")
        if budget is None:
            if any(r["timed_out"] or r["completed_depth"] != r["requested_depth"] for r in (a, b)):
                raise ValueError("Incomplete fixed-depth comparison. Supply --budget-ms for timed searches.")
            if any(a[k] != b[k] for k in ("nodes", "move", "score")):
                raise ValueError("Fixed-depth searches differ")
        ratio = a["elapsed_ms"] / b["elapsed_ms"]
        ratios.append(ratio)
        groups[a["layout"], a["ply"]].append(log(ratio))
    result = {"pairs": len(rows)}
    for name in ("baseline", "candidate"):
        result[name] = search_stats([row[name] for row in rows], budget)
    if budget is None:
        result.update(
            speedup=exp(mean(mean(v) for v in groups.values())),
            median_speedup=median(ratios),
            speedup_ci95=interval(groups, 0.95, exp),
        )
    return result


def elo(score):
    return 400 * log10(score / (1 - score)) if 0 < score < 1 else None


def games(rows):
    """Group color swaps and all runtimes of the same opening into one sample."""
    clusters = defaultdict(list)
    seen = defaultdict(set)
    openings = {}
    runtimes = {row["runtime"] for row in rows}
    expected = {(runtime, color) for runtime in runtimes for color in (1, 2)}
    settings = {(r["preset"], r["budget_ms"], r.get("baseline_budget_ms", r["budget_ms"]),
                 r.get("depth_cap"), r.get("max_moves")) for r in rows}
    if len(settings) != 1:
        raise ValueError("Combine only games with the same preset, clock and limits")
    wins = draws = clock_wins = clock_losses = 0
    for row in rows:
        key = row["layout"], row["seed"]
        if openings.setdefault(key, row["opening"]) != row["opening"]:
            raise ValueError(f"Different openings for {key}")
        game = row["runtime"], row["candidate_side"]
        if game in seen[key]:
            raise ValueError(f"Duplicate game for {key} {game}")
        seen[key].add(game)
        diff = row["candidate_captures"] - row["baseline_captures"]
        wins += diff > 0
        draws += diff == 0
        if diff == 0:
            clock_wins += row["candidate_ms"] < row["baseline_ms"]
            clock_losses += row["candidate_ms"] > row["baseline_ms"]
        points = 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
        clusters[row["layout"], tuple(row["opening"])].append(points)
    if any(group != expected for group in seen.values()):
        raise ValueError("Missing runtime or reversed color for an opening")
    score = (wins + 0.5 * draws) / len(rows)
    _, candidate_budget, baseline_budget, _, _ = settings.pop()
    result = {
        "candidate_budget_ms": candidate_budget, "baseline_budget_ms": baseline_budget,
        "games": len(rows), "openings": len(clusters), "wdl": [wins, draws, len(rows) - wins - draws],
        "score": score, "elo": elo(score),
        "draw_clock_wins_losses": [clock_wins, clock_losses],
    }
    for confidence in (0.95, 0.975):
        bounds = interval(clusters, confidence)
        suffix = f"ci{100 * confidence:g}"
        result["score_" + suffix] = bounds
        result["elo_" + suffix] = [elo(p) for p in bounds] if bounds else None
    for engine in ("baseline", "candidate"):
        result[engine] = {
            "mean_depth": mean(d for r in rows for d in r[engine + "_depths"]),
            "nodes_per_second": 1000 * sum(r[engine + "_nodes"] for r in rows) / sum(r[engine + "_ms"] for r in rows),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["timings", "games"])
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--budget-ms", type=int, help="Required for time-limited paired timings")
    args = parser.parse_args()
    rows = []
    for path in args.paths:
        with path.open(encoding="utf-8-sig") as stream:
            rows.extend(json.loads(line) for line in stream)
    if not rows:
        parser.error("No records")
    if args.kind == "games":
        if args.budget_ms is not None:
            parser.error("Game records include their own clock")
        summarize = games
        fields = ["layout", "runtime"]
        records = rows
    else:
        def summarize(items):
            return timings(items, args.budget_ms)
        fields = ["layout"]
        records = [r["baseline"] for r in rows]
        if len({(r.get("wasm"), r["preset"], r["requested_depth"]) for r in records}) != 1:
            parser.error("Supply timings for one runtime, preset and depth at a time")
    result = {"overall": summarize(rows)}
    for field in fields:
        by_field = defaultdict(list)
        for record, row in zip(records, rows):
            by_field[record[field]].append(row)
        result[field] = {k: summarize(v) for k, v in by_field.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
