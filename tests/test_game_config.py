import unittest
from unittest.mock import patch

from abalone.eval.duel import _build_parser as duel_parser
from abalone.game.board import Board
from abalone.game.cli import Game
from abalone.game.config import GameConfig, merge_config
from abalone.game.main import main as cli_main


class GameConfigTests(unittest.TestCase):
    """Regression checks for config merging and per-side depth validation."""

    def test_global_depth_supports_deep_searches(self):
        for depth in (1, 11, 20, 25):
            self.assertEqual(merge_config(GameConfig(), {"ai_depth": depth}).ai_depth, depth)
        for depth in (0, 26):
            with self.assertRaisesRegex(ValueError, "between 1 and 25"):
                merge_config(GameConfig(), {"ai_depth": depth})

    def test_cli_and_duel_support_the_same_timed_depth_cap(self):
        options = ["--layout", "german_daisy", "--depth", "25", "--move-time-s", "5"]
        args = duel_parser().parse_args(options)
        self.assertEqual((args.depth, args.layout, args.move_time_s), (25, "german_daisy", 5))
        with patch.object(Game, "play", autospec=True) as play:
            cli_main(options + ["--mode", "hva", "--human-side", "white", "--black-ai", "tournament-belgian-3"])
        session = play.call_args.args[0].session
        expected = Board()
        expected.setup_layout("german_daisy")
        self.assertEqual(session.board.cells, expected.cells)
        self.assertEqual(session.config.ai_depth, 25)
        self.assertEqual(session.config.player1_time_per_turn_s, 5)
        self.assertEqual(session.config.player2_time_per_turn_s, GameConfig.player2_time_per_turn_s)

    def test_cli_clock_applies_only_to_ai_sides(self):
        for mode, black, white in (
            ("hvh", GameConfig.player1_time_per_turn_s, GameConfig.player2_time_per_turn_s),
            ("hva", GameConfig.player1_time_per_turn_s, 0),
            ("ava", 0, 0),
        ):
            with self.subTest(mode=mode):
                config = Game(mode=mode, move_time_s=0).session.config
                self.assertEqual(config.player1_time_per_turn_s, black)
                self.assertEqual(config.player2_time_per_turn_s, white)

    def test_per_side_ai_depth_accepts_none(self):
        config = merge_config(GameConfig(), {"black_ai_depth": None, "white_ai_depth": None})
        self.assertIsNone(config.black_ai_depth)
        self.assertIsNone(config.white_ai_depth)

    def test_per_side_ai_depth_accepts_zero(self):
        config = merge_config(GameConfig(), {"black_ai_depth": 0, "white_ai_depth": "3"})
        self.assertEqual(config.black_ai_depth, 0)
        self.assertEqual(config.white_ai_depth, 3)

    def test_per_side_ai_depth_rejects_negative_values(self):
        with self.assertRaisesRegex(ValueError, "black_ai_depth must be non-negative."):
            merge_config(GameConfig(), {"black_ai_depth": -1})

    def test_per_side_ai_depth_rejects_decimal_values(self):
        with self.assertRaisesRegex(ValueError, "white_ai_depth must be an integer."):
            merge_config(GameConfig(), {"white_ai_depth": "1.5"})

        with self.assertRaisesRegex(ValueError, "white_ai_depth must be an integer."):
            merge_config(GameConfig(), {"white_ai_depth": 1.5})

    def test_per_side_ai_depth_rejects_non_numeric_text(self):
        with self.assertRaisesRegex(ValueError, "black_ai_depth must be an integer."):
            merge_config(GameConfig(), {"black_ai_depth": "abc"})

    def test_missing_per_side_depths_preserve_legacy_global_depth(self):
        config = merge_config(GameConfig(ai_depth=4), {"black_ai_id": "kyle"})
        self.assertEqual(config.ai_depth, 4)
        self.assertIsNone(config.black_ai_depth)
        self.assertIsNone(config.white_ai_depth)


if __name__ == "__main__":
    unittest.main()
