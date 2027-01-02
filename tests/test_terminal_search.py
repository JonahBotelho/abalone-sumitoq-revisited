import unittest

from abalone import native
import abalone.ai.minimax as minimax
from abalone.ai.agent import choose_move_with_info
from abalone.ai.heuristics import FEATURE_ORDER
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
    def test_capture_lead_decides_at_the_move_limit(self):
        # One ply left: White has to capture. Two plies left: Black has to avoid losing a marble.
        # Each pair has a win and a draw as the best possible result.
        cases = (
            (WHITE, 1, "b2b,c3b,c4b,c5b,d2b,d3b,d4b,d5b,e4b,e5w,e6w,e7w,f3b,f4b,f5b,"
                       "f6w,f7w,f8w,g5w,g7w,g8w,h5w,h6w,h7w,h8w,i9b|1-1"),
            (WHITE, 0, "c2b,c3b,c4b,d2b,d4b,d5b,d6w,e2w,e4w,e5b,e6b,f2b,f3b,f4w,f5w,"
                       "g3b,g4w,g5w,h4w,h5w,h6w,h8w,i5b|3-2"),
            (BLACK, 1, "b2b,b3b,b6b,c2w,c3b,c4w,c5b,c6b,d4b,d5w,d6b,d7w,e4b,e6w,e8w,"
                       "f6w,f7w,f8w,f9b,g6w,g7b|4-3"),
            (BLACK, 0, "b2b,b3b,b4b,b6b,c3w,c4w,c5b,c6w,c7b,d6w,d7w,e4w,e5w,e6w,e7b,"
                       "e8b,e9b,f7w,f9w,g5b,g7b,g8w|3-3"),
        )
        for side, expected, token in cases:
            with self.subTest(side=side, expected=expected):
                board = Board.from_compact_token(token)
                left = 1 if side == WHITE else 2
                result = self.search_to_limit(board, side, left)
                self.assertEqual(result["completed_depth"], left)
                board.apply_move(result["move"], side)
                opponent = WHITE if side == BLACK else BLACK
                margin = board.score[side] - board.score[opponent]
                if left == 2:
                    for reply in generate_legal_moves(board, opponent):
                        child = board.copy()
                        child.apply_move(reply, opponent)
                        margin = min(margin, child.score[side] - child.score[opponent])
                self.assertEqual((margin > 0) - (margin < 0), expected)

    @unittest.skipUnless(native.is_available(), "native extension not built")
    def test_evaluation_still_ranks_equal_results_at_the_move_limit(self):
        token = ("b2b,b3b,b4b,c3b,c4b,c5b,d4b,d5b,d6b,e5b,e6b,f6b,"
                 "f8w,g6w,g7w,g8w,g9w,h6w,h7w,h8w,h9w,i7w,i8w|{}")
        for score, side in (("3-2", BLACK), ("3-2", WHITE)):
            with self.subTest(side=side):
                board = Board.from_compact_token(token.format(score))
                scores = set()
                for avoid in (None, self.search_to_limit(board, side, 1)["move"]):
                    result = self.search_to_limit(board, side, 1, avoid)
                    lead = 1 if side == BLACK else -1
                    self.assertAlmostEqual(result["score"] / minimax.TERMINAL_SCORE, lead / 2, places=1)
                    scores.add(result["score"])
                self.assertEqual(len(scores), 2)
                self.assertEqual(max(scores), self.search_to_limit(board, side, 1)["score"])

    def search_to_limit(self, board, side, left, avoid=None):
        agent = get_agent("tournament-belgian-3")
        return native.search_weighted(
            board, side, [agent.evaluator.weights[name] for name in FEATURE_ORDER], depth=left,
            max_quiescence_depth=agent.max_quiescence_depth, time_budget_ms=None, remaining_game_moves=left,
            tie_break=agent.tie_break, avoid_move=avoid, root_candidate_limit=0)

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
