"""Offline checks for the AbalonePostMortem CLI and browser adapter."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from abalone.ai.registry import get_agent
from abalone.game import postmortem as site
from abalone.game.board import BLACK, WHITE, Board, Move, NAME_TO_DIR


class PostmortemTests(unittest.TestCase):
    def test_cells_and_captures(self):
        board = Board()
        board.setup_standard()
        cells = [[8 - r, c - 1, side] for side, color in site.COLORS.items()
                 for r, c in board.get_marbles(color)]
        cells.remove([0, 4, "w"])
        actual = site.read_board(cells)
        self.assertEqual(actual.get((0, 1)), BLACK)
        self.assertEqual(actual.get((8, 6)), WHITE)
        self.assertEqual(actual.score, {BLACK: 1, WHITE: 0})
        with self.assertRaises(ValueError):
            site.read_board(cells + [cells[0]])

    def test_depth_up_to_twenty_five(self):
        parser = site.build_parser()
        for depth in (1, 11, 20, 21, 25):
            self.assertEqual(parser.parse_args(["--depth", str(depth)]).depth, depth)

    def test_invalid_options_fail_before_launch(self):
        for args in (["--model", "unknown"], ["--depth", "0"], ["--depth", "26"],
                     ["--time-limit", "nan"], ["--time-limit", "0"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    site.main(args)
                self.assertEqual(error.exception.code, 2)

    @patch("abalone.game.postmortem.choose_move_with_info")
    def test_white_search_uses_budget_limit_and_previous_move(self, choose):
        page = Mock()
        page.evaluate.return_value = "i G5 5"
        agent = get_agent("kyle")
        turn = dict(gameId=4, turn=78, moveLimit=80, side="w", cells=[[2, 4, "w"]],
                    avoid={"dir": 3, "marbles": [[2, 4]]})
        choose.return_value.move = Move(((6, 5),), NAME_TO_DIR["SE"])
        choose.return_value.completed_depth = 3
        choose.return_value.nodes = 1234567
        choose.return_value.elapsed_ms = 215.2
        with redirect_stdout(io.StringIO()) as output:
            site.play_turn(page, turn, agent, 8, 250)
        row = output.getvalue().rstrip()
        self.assertEqual(row.split(), ["78", "White", "i", "G5", "5", "3", "1,234,567", "215"])
        self.assertEqual(row.index("i G5"), site.MOVE_HEADER.index("Move"))
        self.assertEqual(row.index("1,234,567") + len("1,234,567"), site.MOVE_HEADER.index("Nodes") + 5)
        self.assertEqual(len(row), len(site.MOVE_HEADER))
        self.assertEqual(choose.call_args.args[1], WHITE)
        self.assertIs(choose.call_args.kwargs["agent"], agent)
        config = choose.call_args.kwargs["config"]
        self.assertEqual((config.depth, config.time_budget_ms, config.remaining_game_moves), (8, 250, 3))
        self.assertEqual(config.avoid_move, Move(((6, 5),), NAME_TO_DIR["SW"]))
        page.evaluate.assert_called_once_with(site.SUBMIT, {"id": 4, "dir": 2, "marbles": [[2, 4]]})


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest("Playwright not installed")
        playwright = sync_playwright().start()
        cls.addClassCleanup(playwright.stop)
        if not Path(playwright.chromium.executable_path).exists():
            raise unittest.SkipTest("Playwright Chromium not installed")
        cls.browser = playwright.chromium.launch()
        cls.addClassCleanup(cls.browser.close)

    def test_only_plays_once_after_click_and_discards_stale_result(self):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.add_init_script(site.ARM_ON_CLICK)
        page.route("**/*", lambda route: route.fulfill(content_type="text/html", body="""
            <button id="new-game">New game</button>
            <form id="move-form"><input id="move-text"></form><div id="status">Draw</div>
            <script>
                let gameId = 1, settings = {human: 'b'}, positions = ['start'], history = [];
                let state = {side: 'b', turn: 1, moveLimit: 80, cells: [[6,2,'b']],
                             moves: [{dir: 0, marbles: [[6,2]], text: 'i C3 1'}]};
                const canInteract = () => !state.over && state.side === settings.human;
                document.querySelector('#new-game').onclick = () => ++gameId;
                document.querySelector('form').onsubmit = event => {
                    event.preventDefault();
                    history.push(document.querySelector('input').value);
                    event.target.reset();
                };
            </script>
        """))
        page.goto(site.URL)
        self.assertFalse(page.evaluate(site.NEXT_TURN))
        page.click("#new-game")
        self.assertFalse(page.evaluate(site.NEXT_TURN))  # old board during reset
        page.evaluate("state = {...state}")
        turn = page.evaluate(site.NEXT_TURN)
        move = dict(id=turn["gameId"], dir=0, marbles=[[6, 2]])
        page.click("#new-game")
        self.assertIsNone(page.evaluate(site.SUBMIT, move))
        page.evaluate("state = {...state, side: 'w'}")
        self.assertFalse(page.evaluate(site.NEXT_TURN))
        page.evaluate("state = {...state, side: 'b'}")
        move["id"] = page.evaluate(site.NEXT_TURN)["gameId"]
        self.assertEqual(page.evaluate(site.SUBMIT, move), "i C3 1")
        self.assertFalse(page.evaluate(site.NEXT_TURN))
        self.assertEqual(page.evaluate("history"), ["i C3 1"])
        page.evaluate("state = {...state, over: 'draw'}")
        self.assertIn("Draw", page.evaluate(site.NEXT_TURN)["message"])
        self.assertFalse(page.evaluate(site.NEXT_TURN))
