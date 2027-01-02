"""Small deterministic checks for cross-build measurements."""

from contextlib import contextmanager, redirect_stderr
import io
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from abalone.game.board import BLACK, WHITE, Board
from scripts import benchmark_native as bench

FIXTURES = Path(__file__).parent / "fixtures"


class BenchmarkTests(unittest.TestCase):
    def test_search_corpus_and_frozen_weights(self):
        args = SimpleNamespace(positions=FIXTURES / "search_positions.jsonl",
                               layouts=list(bench.PRESETS), reply=False)
        cases = list(bench.timing_positions(args))
        for layout in bench.PRESETS:
            turns = [(ply, player) for name, _, player, ply in cases if name == layout]
            self.assertEqual(turns, [(i, BLACK if i % 2 == 0 else WHITE) for i in (0, 1, 9, 18, 31, 46, 53)])
        weights = bench.read_weights(FIXTURES / "tournament-belgian-3-baseline.json")
        self.assertEqual(len(weights), 9)
        self.assertEqual(weights[:3], [42225.031, 699.233, 132.311])

    @unittest.skipUnless(shutil.which("node"), "Node.js is required")
    def test_wasm_benchmark_excludes_warmup_and_decodes_the_move(self):
        args = SimpleNamespace(
            engine=bench.REPO_ROOT / "abalone" / "static" / "wasm",
            positions=FIXTURES / "search_positions.jsonl", layouts=["standard"], reply=False,
            preset="tournament-belgian-3", weights=FIXTURES / "tournament-belgian-3-baseline.json",
            depths=[5], budget_ms=None, max_moves=80, wasm="st",
        )
        rows = list(bench.benchmark(args))
        self.assertEqual([r["remaining_game_moves"] for r in rows], [80, 79, 71, 62, 49, 34, 27])
        self.assertTrue(all(r["completed_depth"] == 5 and not r["timed_out"] for r in rows))
        self.assertEqual(rows[0]["move"], "3:a1d4")
        self.assertAlmostEqual(rows[0]["score"], 6657.593)

    def test_paired_games_replay_the_same_opening_from_both_sides(self):
        class Engine:
            def __init__(self, weights):
                self.weights = weights
                self.calls = []

            def __call__(self, board, player, remaining, avoid):
                self.calls.append((board.to_compact_token(), player, remaining))
                return bench.timed_turn(board, player, args.preset, args.depth, remaining,
                                        args.budget_ms, self.weights, avoid)

        args = SimpleNamespace(preset="tournament-belgian-3", opening_plies=3, max_moves=8,
                               depth=2, budget_ms=1000, wasm=None)
        engines = Engine(bench.read_weights(FIXTURES / "tournament-belgian-3-baseline.json")), Engine(None)
        rows = list(bench.play_pair(args, engines, "german_daisy", 5401))
        self.assertEqual([row["candidate_side"] for row in rows], [BLACK, WHITE])
        self.assertEqual(rows[0]["opening"], rows[1]["opening"])
        self.assertEqual(len(rows[0]["opening"]), 3)
        self.assertEqual(len(rows[0]["moves"]), 5)
        self.assertEqual(engines[0].calls[0], engines[1].calls[2])
        for engine in engines:
            self.assertEqual(len(engine.calls), 5)
        for row in rows:
            self.assertEqual(row["baseline_budget_ms"], row["budget_ms"])
            self.assertEqual(len(row["move_ms"]), len(row["moves"]))
            self.assertAlmostEqual(sum(row["move_ms"]), row["baseline_ms"] + row["candidate_ms"])

    def test_asymmetric_clocks_follow_build_across_color_swap(self):
        args = SimpleNamespace(preset="tournament-belgian-3", opening_plies=3, max_moves=5,
                               depth=60, budget_ms=1000, baseline_budget_ms=5000, wasm=None,
                               engine="new", baseline="old", weights=None, baseline_weights=None,
                               layouts=["standard"], seed=7001, pairs=1)
        calls = []

        @contextmanager
        def player(args, directory, weights, *, budget_ms=None):
            budget = args.budget_ms if budget_ms is None else budget_ms

            def play(board, side, remaining, avoid):
                calls.append((directory, side, budget))
                return bench.timed_turn(board, side, args.preset, 1, remaining, budget, weights, avoid)

            yield play

        with patch.object(bench, "match_player", player), redirect_stderr(io.StringIO()):
            rows = list(bench.matches(args))
        self.assertEqual(calls[2:], [
            ("old", WHITE, 5000), ("new", BLACK, 1000),
            ("new", WHITE, 1000), ("old", BLACK, 5000),
        ])
        self.assertEqual([(r["baseline_budget_ms"], r["budget_ms"]) for r in rows],
                         [(5000, 1000), (5000, 1000)])

    def test_native_match_passes_override_to_worker(self):
        args = SimpleNamespace(preset="tournament-belgian-3", depth=60, budget_ms=1000, wasm=None)
        board = Board()
        with patch.object(bench, "ProcessPoolExecutor") as pool:
            with bench.match_player(args, Path("old"), None, budget_ms=5000) as play:
                play(board, BLACK, 117, None)
            pool.return_value.__enter__.return_value.submit.assert_called_once_with(
                bench.timed_turn, board, BLACK, args.preset, 60, 117, 5000, None, None)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required")
    def test_wasm_match_keeps_workers_alive_and_honors_repeat_exclusion(self):
        directory = bench.REPO_ROOT / "abalone" / "static" / "wasm"
        board = Board()
        board.setup_layout("standard")
        for mode in ("mt", "st"):
            args = SimpleNamespace(preset="tournament-belgian-3", depth=2, budget_ms=1000, wasm=mode)
            with (self.subTest(mode=mode), patch.object(bench, "wasm_case", wraps=bench.wasm_case) as case,
                  bench.match_player(args, directory, None, budget_ms=5000) as play):
                first = play(board, BLACK, 80, None)
                self.assertEqual(case.call_args.args[5], 5000)
                restricted = play(board, BLACK, 80, first["move"])
                self.assertTrue(restricted["avoidance_applied"])
                self.assertNotEqual(restricted["move"], first["move"])
                self.assertTrue(board.is_legal_move(restricted["move"], BLACK))
                self.assertEqual(play(board, BLACK, 80, None)["move"], first["move"])

    def test_fixed_depth_comparison_rejects_partial_pairs(self):
        args = SimpleNamespace(baseline="old", engine="new", pairs=1, batches=1,
                               weights=None, baseline_weights=None, depths=[10], budget_ms=None)
        partial = [dict(layout="standard", requested_depth=10, timed_out=True, completed_depth=9)]
        with patch.object(bench, "timing_subprocess", return_value=partial):
            with self.assertRaisesRegex(RuntimeError, "Incomplete fixed-depth"):
                list(bench.paired_timings(args))

    def test_timed_comparison_includes_searches_below_the_cap(self):
        args = SimpleNamespace(baseline="old", engine="new", pairs=1, batches=1,
                               weights=None, baseline_weights=None, depths=[25], budget_ms=250)
        def measure(engine, *unused, **kwargs):
            return [dict(layout="standard", requested_depth=25, timed_out=True,
                         completed_depth=13 if engine == "old" else 17)]

        output = io.StringIO()
        with patch.object(bench, "timing_subprocess", measure), redirect_stderr(output):
            pairs = list(bench.paired_timings(args))
        self.assertEqual(len(pairs), 1)
        self.assertIn("median completed depth 13 -> 17", output.getvalue())
        self.assertIn("cap reached 0/1 -> 0/1", output.getvalue())
