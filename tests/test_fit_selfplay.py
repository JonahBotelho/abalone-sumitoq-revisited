"""The offline fitter should reuse completed games without mixing experiments."""

import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from abalone.ai.registry import get_agent_weights
from abalone.game.board import BLACK, WHITE, Board
from scripts import fit_selfplay as training


class TrainingTests(unittest.TestCase):
    def test_sample_cache_reuses_games_for_a_new_mix_and_rejects_different_inputs(self):
        agent = "tournament-belgian-3"
        weights = get_agent_weights(agent)
        board = Board()
        board.setup_standard()
        game = SimpleNamespace(move_history=[
            dict(player=BLACK if i % 2 == 0 else WHITE, snapshot=board,
                 search=dict(completed_depth=11, score=i * 100))
            for i in range(15)
        ])
        with tempfile.TemporaryDirectory() as output, patch.object(
            training, "run_game_session", return_value=game,
        ) as run:
            params = dict(sample_dir=Path(output), agent=agent, depth=11, workers=1, max_moves=80,
                          move_time_s=0, engine_hash="original", mix=0.25)

            def collect(values=weights, **changes):
                args = SimpleNamespace(**(params | changes))
                return training.samples((args, "standard", 44, values))

            rows, depths, reused = collect()
            self.assertFalse(reused)
            self.assertEqual(depths, [11, 11])
            self.assertEqual([target for _, target in rows], [50, -50])
            self.assertEqual(collect(mix=0.4), (rows, depths, True))
            for change in (dict(depth=20), dict(engine_hash="other"), dict(move_time_s=2),
                           dict(workers=3), dict(max_moves=75), dict(values=weights | {"center": 100})):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "settings differ"):
                    collect(**change)
            run.assert_called_once()
            self.assertEqual(collect(), (rows, depths, True))

    def test_training_and_validation_openings_do_not_overlap(self):
        board = Board()
        board.setup_standard()
        legal = training.generate_legal_moves(board, BLACK)
        training_seeds = range(131, 141)
        used = {random.Random(seed).choice(legal) for seed in training_seeds}
        held_out = training.held_out_openings("standard", training_seeds, 32, 1901)
        self.assertFalse(used.intersection(held_out))
        self.assertEqual(len(set(held_out)), 32)
        self.assertEqual(held_out, training.held_out_openings("standard", training_seeds, 32, 1901))

    def test_prior_requires_finite_weights_and_positive_material(self):
        weights = get_agent_weights("tournament-belgian-3")
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "prior.json"
            for bad in ({}, weights | {"marble": 0}, weights | {"push": float("inf")}):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    training.read_weights(path)
            path.write_text(json.dumps(weights), encoding="utf-8")
            self.assertEqual(training.read_weights(path), weights)


if __name__ == "__main__":
    unittest.main()
