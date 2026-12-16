import unittest

from abalone import native
import abalone.ai.minimax as minimax
from abalone.ai.agent import choose_move_with_info
from abalone.ai.types import AgentConfig
from abalone.game.board import BLACK, WHITE, Board
from abalone.ai.registry import get_agent
from abalone.native import generate_legal_moves


class TerminalSearchTests(unittest.TestCase):
    """Regression coverage for forced terminal-win move selection."""

    BOARD_TOKEN = "a5w,b1w,d1w,d6w,e5b,e6b,f2b,f6b,f8b,g4w,g5w,g7b,g9b,h5w,h7w,h8b,i7b,i9w|5-5"

    def test_immediate_sixth_capture_beats_nonterminal_heuristics(self):
        board = Board.from_compact_token(self.BOARD_TOKEN)
        agent = get_agent("tournament-belgian-1")
        winning_moves = []

        for move in generate_legal_moves(board, BLACK):
            child = board.copy()
            child.apply_move(move, BLACK)
            if child.score[BLACK] >= 6:
                winning_moves.append(move.to_notation())

        result = choose_move_with_info(
            board,
            BLACK,
            agent=agent,
            config=AgentConfig(depth=3),
        )

        self.assertEqual(set(winning_moves), {"2:g7i9", "3:f6i9"})
        self.assertIsNotNone(result.move)
        self.assertIn(result.move.to_notation(), winning_moves)
        self.assertGreaterEqual(result.score, minimax.TERMINAL_SCORE)

    @unittest.skipUnless(native.is_available(), "native extension not built")
    def test_native_weighted_path_short_circuits_immediate_terminal_win(self):
        board = Board.from_compact_token(self.BOARD_TOKEN)
        agent = get_agent("tournament-belgian-1")

        result = choose_move_with_info(
            board,
            BLACK,
            agent=agent,
            config=AgentConfig(depth=3, root_candidate_limit=5),
        )

        self.assertIsNotNone(result.move)
        self.assertIn(result.move.to_notation(), {"2:g7i9", "3:f6i9"})
        self.assertEqual(result.score, minimax.TERMINAL_SCORE)
        self.assertEqual(result.completed_depth, 1)

    def test_winning_move_tie_breaks_and_candidates_with_no_clock_left(self):
        agent = get_agent("tournament-belgian-3")
        for player in (BLACK, WHITE):
            board = Board.from_compact_token(self.BOARD_TOKEN)
            if player == WHITE:
                for pos, side in board.cells.items():
                    if side:
                        board.cells[pos] = BLACK if side == WHITE else WHITE
            for policy, best in (("first", "3:f6i9"), ("lexicographic", "2:g7i9")):
                for limit in (0, 1, 5):
                    with self.subTest(player=player, policy=policy, limit=limit):
                        config = AgentConfig(
                            depth=25, time_budget_ms=0, tie_break=policy, root_candidate_limit=limit,
                            analysis_evaluator_id=agent.id, board_token_before=board.to_compact_token(),
                        )
                        result = choose_move_with_info(board, player, agent=agent, config=config)
                        self.assertEqual(result.move.to_notation(), best)
                        self.assertEqual(result.score, minimax.TERMINAL_SCORE)
                        self.assertEqual((result.completed_depth, result.nodes, result.timed_out), (1, 0, False))
                        self.assertEqual(result.board_token_before, board.to_compact_token())
                        self.assertEqual(result.analysis_evaluator_id, agent.id)
                        self.assertEqual(result.root_candidates, [
                            {"notation": move, "score": minimax.TERMINAL_SCORE, "depth": 1}
                            for move in ("2:g7i9", "3:f6i9")[:limit]
                        ] or None)


if __name__ == "__main__":
    unittest.main()
