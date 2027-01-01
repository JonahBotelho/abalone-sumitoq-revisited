"""Book coverage, live fallbacks and exact-position safeguards."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from abalone.ai.agent import choose_move_with_info
from abalone.ai.openings import book_settings, load_book, lookup_opening, position_key, read_entry
from abalone.ai.registry import get_agent
from abalone.ai.types import AgentConfig, resolve_agent_config
from abalone.game import postmortem
from abalone.game.board import BLACK, WHITE, Board
from abalone.game.config import GameConfig, MAX_SEARCH_DEPTH, MODE_AVA, MODE_HVA
from abalone.game.session import GameSession
from abalone.native import generate_legal_moves
from scripts import build_opening_book
from scripts.build_opening_book import opening_positions


BOOK_DEPTH = 30


class OpeningBookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = get_agent("tournament-belgian-3")
        cls.board = Board()
        cls.board.setup_layout("belgian_daisy")
        cls.config = AgentConfig(depth=BOOK_DEPTH, time_budget_ms=20, use_opening_book=True, remaining_game_moves=80)
        cls.resolved = resolve_agent_config(cls.agent, cls.config)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required")
    def test_browser_session_openings_and_opponent_time(self):
        subprocess.run(["node", str(Path(__file__).with_name("browser_search.mjs"))], check=True, timeout=60)

    def test_generator_retries_only_unfinished_searches_with_matching_settings(self):
        attempts = []

        def search(board, player, agent, config):
            attempts.append(position_key(board, player))
            complete = len(attempts) > 1
            return SimpleNamespace(move=generate_legal_moves(board, player)[0], score=7.0, nodes=12,
                                   timed_out=not complete, completed_depth=config.depth if complete else 24)

        with tempfile.TemporaryDirectory() as directory, patch.object(build_opening_book, "search_best_move", search):
            path = Path(directory) / "book.json"
            argv = ["build_opening_book.py", "--output", str(path), "--roots-only", "--resume"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as interrupted:
                    build_opening_book.main()
                self.assertEqual(interrupted.exception.code, 1)
                partial = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(len(partial["entries"]), 2)
                self.assertNotIn(attempts[0], partial["entries"])
                self.assertNotIn("covered_plies", partial)
                build_opening_book.main()
                self.assertEqual(len(attempts), 4)
                self.assertEqual(attempts[-1], attempts[0])
                complete = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(len(complete["entries"]), 3)
                self.assertEqual(complete["covered_plies"], 1)
                argv.extend(["--depth", "22"])
                with self.assertRaises(SystemExit) as mismatch:
                    build_opening_book.main()
                self.assertEqual(mismatch.exception.code, 2)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), complete)

    def test_published_book_covers_all_starts_and_every_reply(self):
        book = load_book()
        self.assertEqual(book["settings"], book_settings(self.agent, BOOK_DEPTH))
        expected = set()
        continuations = book["entries"] if book["covered_plies"] == 3 else None
        for label, board, player in opening_positions(continuations=continuations):
            with self.subTest(label=label):
                key = position_key(board, player)
                expected.add(key)
                self.assertIn(key, book["entries"])
                result = choose_move_with_info(board, player, config=self.config, agent=self.agent)
                self.assertEqual(result.decision_source, "opening_book")
                self.assertEqual(result.nodes, 0)
                self.assertEqual(result.completed_depth, book["entries"][key].get("depth", BOOK_DEPTH))
                self.assertGreaterEqual(result.completed_depth, BOOK_DEPTH)
                self.assertFalse(result.timed_out)
                self.assertTrue(board.is_legal_move(result.move, player))
                self.assertEqual(result.move.to_notation(), book["entries"][key]["move"])
                self.assertEqual(result.score, book["entries"][key]["score"])
        self.assertEqual(len(list(opening_positions())), 179)
        self.assertGreaterEqual(len(expected), 179)
        self.assertEqual(expected, set(book["entries"]))

    def test_book_is_limited_to_compatible_searches(self):
        for overrides in [
            dict(depth=self.agent.default_depth - 1), dict(depth=MAX_SEARCH_DEPTH, time_budget_ms=None),
            dict(opening_seed=0), dict(root_candidate_limit=2), dict(analysis_evaluator_id="other"),
            dict(avoid_move=generate_legal_moves(self.board, BLACK)[0]),
            dict(remaining_game_moves=39), dict(max_quiescence_depth=2), dict(tie_break="first"),
        ]:
            with self.subTest(overrides=overrides):
                config = replace(self.resolved, **overrides)
                self.assertIsNone(lookup_opening(self.board, BLACK, self.agent, config))
        # A clock ends the search long before this depth, so the book still helps.
        self.assertIsNotNone(lookup_opening(
            self.board, BLACK, self.agent, replace(self.resolved, depth=MAX_SEARCH_DEPTH)))
        self.assertIsNone(lookup_opening(self.board, WHITE, self.agent, self.resolved))
        self.assertIsNone(lookup_opening(self.board, BLACK, get_agent("default"), self.resolved))
        changed = self.board.copy()
        changed.score[WHITE] += 1
        self.assertIsNone(lookup_opening(changed, BLACK, self.agent, self.resolved))

    def test_an_entry_can_be_deeper_than_the_book(self):
        key = position_key(self.board, BLACK)
        move = generate_legal_moves(self.board, BLACK)[0].to_notation()
        settings = book_settings(self.agent, BOOK_DEPTH)
        for depth, remaining, expected in [(36, 80, 36), (36, 45, None), (36, 46, 36), (28, 80, None),
                                           (MAX_SEARCH_DEPTH + 1, 80, None), ("36", 80, None)]:
            book = {"settings": settings, "entries": {key: {"score": 0, "move": move, "depth": depth}}}
            with self.subTest(depth=depth, remaining=remaining), \
                    patch("abalone.ai.openings.load_book", return_value=book):
                hit = lookup_opening(self.board, BLACK, self.agent,
                                     replace(self.resolved, remaining_game_moves=remaining))
                self.assertEqual(hit and hit[2], expected)

    def test_deepening_keeps_the_last_finished_depth(self):
        def search(board, player, agent, config):
            return SimpleNamespace(move=generate_legal_moves(board, player)[0], score=float(config.depth), nodes=12,
                                   timed_out=config.depth > 34, completed_depth=min(config.depth, 34))

        key = position_key(self.board, BLACK)
        move = generate_legal_moves(self.board, BLACK)[-1].to_notation()
        book = {"settings": book_settings(self.agent, BOOK_DEPTH), "entries": {key: {"score": 1.0, "move": move}}}
        with tempfile.TemporaryDirectory() as directory, patch.object(build_opening_book, "search_best_move", search):
            path = Path(directory) / "book.json"
            path.write_text(json.dumps(book), encoding="utf-8")
            argv = ["build_opening_book.py", "--output", str(path), "--deepen", "--depth", "40", "--budget-ms", "60000"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                build_opening_book.main()
            entry = json.loads(path.read_text(encoding="utf-8"))["entries"][key]
        self.assertEqual(entry, {"move": generate_legal_moves(self.board, BLACK)[0].to_notation(),
                                 "score": 34.0, "depth": 34})

    def test_deepening_follows_a_new_opening_move(self):
        def search(board, player, agent, config):
            return SimpleNamespace(move=generate_legal_moves(board, player)[1], score=float(config.depth), nodes=12,
                                   timed_out=position_key(board, player) == too_slow, completed_depth=config.depth)

        def any_move(board, player, index=0):
            return {"score": 1.0, "move": generate_legal_moves(board, player)[index].to_notation()}

        entries = {position_key(board, player): any_move(board, player) for _, board, player in opening_positions()}
        old = dict(entries)
        for _, board, player in opening_positions(continuations=old):
            entries.setdefault(position_key(board, player), any_move(board, player))
        book = {"settings": book_settings(self.agent, BOOK_DEPTH), "entries": entries, "covered_plies": 3}
        with tempfile.TemporaryDirectory() as directory, patch.object(build_opening_book, "search_best_move", search):
            path = Path(directory) / "book.json"
            path.write_text(json.dumps(book), encoding="utf-8")
            argv = ["build_opening_book.py", "--output", str(path), "--deepen", "--depth", "32"]
            moved = {position_key(board, player): any_move(board, player, 1)
                     for _, board, player in opening_positions(roots_only=True)}
            expected = {position_key(board, player) for _, board, player in opening_positions(continuations=moved)}
            too_slow = next(iter(expected - old.keys()))
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as interrupted:
                    build_opening_book.main()
                self.assertEqual(interrupted.exception.code, 1)
                partial = json.loads(path.read_text(encoding="utf-8"))["entries"]
                self.assertEqual(set(partial), expected - {too_slow})
                too_slow = None
                build_opening_book.main()
            entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        self.assertEqual(set(entries), expected)
        self.assertEqual({entry["depth"] for entry in entries.values()}, {32})

    def test_illegal_malformed_and_stale_entries_fall_back(self):
        key = position_key(self.board, BLACK)
        move = generate_legal_moves(self.board, BLACK)[0].to_notation()
        for entry in [None, 42, {}, {"score": 0, "move": "bogus"}, {"score": True, "move": move},
                      {"score": float("inf"), "move": move}, {"score": 10**500, "move": move}]:
            with self.subTest(entry=entry):
                self.assertIsNone(read_entry({key: entry}, self.board, BLACK))
        settings = book_settings(self.agent, BOOK_DEPTH)
        for overrides in [dict(version=1), dict(weights=[]), dict(depth=18), dict(agent_id="other"),
                          dict(network=None), dict(network="0" * 16)]:
            book = {"settings": settings | overrides, "entries": {key: {"score": 0, "move": move}}}
            with patch("abalone.ai.openings.load_book", return_value=book):
                self.assertIsNone(lookup_opening(self.board, BLACK, self.agent, self.resolved))
        with patch("abalone.ai.openings.load_book", return_value={}):
            result = choose_move_with_info(
                self.board, BLACK, config=replace(self.config, is_opening_turn=True), agent=self.agent,
            )
            self.assertEqual(result.decision_source, "opening_random")

    def test_only_unseeded_human_games_use_the_book(self):
        for mode, seed, source in [(MODE_HVA, None, "opening_book"), (MODE_HVA, 7, "opening_random"),
                                   (MODE_AVA, None, "opening_random")]:
            with self.subTest(mode=mode, seed=seed):
                config = GameConfig(mode=mode, human_side=WHITE, black_ai_id=self.agent.id, max_moves=80)
                session = GameSession(config=config, opening_seed=seed)
                session.reset()
                self.assertEqual(session.apply_agent_move()["search"]["decision_source"], source)

    def test_postmortem_submits_the_book_move_in_site_coordinates(self):
        page = Mock()
        page.evaluate.return_value = None
        for layout, board, _ in opening_positions(roots_only=True):
            for ply, side in enumerate(("b", "w"), start=1):
                with self.subTest(layout=layout, side=side):
                    player = postmortem.COLORS[side]
                    move, _, _ = lookup_opening(board, player, self.agent, self.resolved)
                    cells = [[8 - r, c - 1, color] for color, value in postmortem.COLORS.items()
                             for r, c in board.get_marbles(value)]
                    turn = dict(gameId=42, turn=ply, side=side, moveLimit=80, cells=cells)
                    with patch("abalone.ai.agent.search_best_move", side_effect=AssertionError("live search")):
                        postmortem.play_turn(page, turn, self.agent, 25, 5000)
                    page.evaluate.assert_called_with(postmortem.SUBMIT, {
                        "id": 42,
                        "dir": postmortem.DIRECTIONS.index(move.direction),
                        "marbles": [[8 - r, c - 1] for r, c in move.marbles],
                    })
                    board.apply_move(move, player)


if __name__ == "__main__":
    unittest.main()
