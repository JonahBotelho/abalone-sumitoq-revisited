"""Checks for color balance, clustering and complete timing comparisons."""

import unittest

from scripts import benchmark_stats as stats


def game(runtime, side, seed, result):
    return {
        "layout": "standard", "seed": seed, "runtime": runtime, "candidate_side": side,
        "opening": [str(seed)], "preset": "test", "budget_ms": 1000,
        "baseline_captures": 2, "candidate_captures": 2 + result,
        "baseline_ms": 5, "candidate_ms": 4, "baseline_nodes": 13, "candidate_nodes": 14,
        "baseline_depths": [11], "candidate_depths": [12],
    }


class BenchmarkStatsTests(unittest.TestCase):
    def test_opening_is_the_sampling_unit_and_clock_breaks_no_draws(self):
        rows = [game(runtime, side, seed, result) for runtime in ("native", "mt", "st")
                for side in (1, 2) for seed, result in enumerate((1, -1, 0))]
        result = stats.games(rows)
        self.assertEqual(result["openings"], 3)
        self.assertEqual(result["wdl"], [6, 6, 6])
        self.assertEqual(result["draw_clock_wins_losses"], [6, 0])
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["elo"], 0)
        self.assertEqual(result["score_ci97.5"], [0.0, 1.0])
        self.assertEqual(result["score_ci95"], [0.0, 1.0])
        self.assertEqual(result["baseline_budget_ms"], 1000)
        self.assertEqual(result["candidate"]["nodes_per_second"], 3500)

    def test_both_clocks_must_match_even_for_legacy_rows(self):
        rows = [game("native", side, seed, 0) for seed in range(2) for side in (1, 2)]
        rows[0]["baseline_budget_ms"] = 1000
        self.assertEqual(stats.games(rows)["elo_ci95"], [0, 0])
        rows[0]["baseline_budget_ms"] = 5000
        with self.assertRaisesRegex(ValueError, "clock"):
            stats.games(rows)
        for row in rows:
            row["baseline_budget_ms"] = 5000
        self.assertEqual(stats.games(rows)["baseline_budget_ms"], 5000)

    def test_incomplete_or_mismatched_games_are_rejected(self):
        black, white = [game("native", side, 7, 0) for side in (1, 2)]
        for rows in ([black], [black, black], [black, dict(white, opening=["other"])],
                     [black, dict(white, runtime="mt")], [black, dict(white, budget_ms=300)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                stats.games(rows)

    def test_timing_checks_and_budget_accounting(self):
        a = dict(elapsed_ms=200, nodes=200, score=1, move="m", layout="standard", ply=7,
                 requested_depth=10, completed_depth=10, timed_out=False, preset="test", remaining_game_moves=73)
        b = dict(a, elapsed_ms=100)
        rows = [dict(baseline=a, candidate=b)]
        result = stats.timings(rows, None)
        self.assertEqual(result["speedup"], 2)
        self.assertIsNone(result["speedup_ci95"])
        b["nodes"] += 1
        with self.assertRaises(ValueError):
            stats.timings(rows, None)
        b.update(completed_depth=9, timed_out=True)
        with self.assertRaises(ValueError):
            stats.timings(rows, None)
        result = stats.timings(rows, 95)
        self.assertEqual(result["candidate"]["max_overrun_ms"], 5)
        self.assertEqual(result["candidate"]["reached_cap"], 0)
        self.assertEqual(result["baseline"]["over_100ms"], 1)
