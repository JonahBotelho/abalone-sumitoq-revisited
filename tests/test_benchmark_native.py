"""Small deterministic checks for cross-build measurements."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from abalone.game.board import BLACK, WHITE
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
            def __init__(self):
                self.calls = []

            def submit(self, fn, board, player, preset, depth, remaining, budget, weights, avoid):
                self.calls.append((board.to_compact_token(), player, remaining, weights))
                result = fn(board, player, preset, depth, remaining, budget, weights, avoid)
                return SimpleNamespace(result=lambda: result)

        args = SimpleNamespace(preset="tournament-belgian-3", opening_plies=3, max_moves=8,
                               depth=2, budget_ms=1000)
        engines = Engine(), Engine()
        weights = (bench.read_weights(FIXTURES / "tournament-belgian-3-baseline.json"), None)
        rows = list(bench.play_pair(args, engines, weights, "german_daisy", 5401))
        self.assertEqual([row["candidate_side"] for row in rows], [BLACK, WHITE])
        self.assertEqual(rows[0]["opening"], rows[1]["opening"])
        self.assertEqual(len(rows[0]["opening"]), 3)
        self.assertEqual(len(rows[0]["moves"]), 5)
        self.assertEqual(engines[0].calls[0][:3], engines[1].calls[2][:3])
        for i, engine in enumerate(engines):
            self.assertEqual(len(engine.calls), 5)
            self.assertTrue(all(call[3] == weights[i] for call in engine.calls))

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
