import http.client
import json
import re
import shutil
import subprocess
import unittest
from contextlib import closing
from pathlib import Path
from threading import Thread

from abalone import native
from abalone.ai.heuristics import DEFAULT_WEIGHTS, FEATURE_ORDER
from abalone.ai.minimax import search_best_move
from abalone.ai.types import AgentConfig
from abalone.game.board import (
    BLACK,
    WHITE,
    DIRECTION_INDEX,
    DIRECTIONS,
    ORDERED_VALID_POSITIONS,
    POSITION_INDEX,
    Board,
    Move,
    str_to_pos,
)
from abalone.game.server import Handler, ThreadingHTTPServer
from abalone.ai.registry import ALL_AGENTS, get_agent, get_agent_weights
from tests import test_network, test_terminal_search
from tests.test_native_parity import EXPECTED_EVALUATIONS, EXPECTED_MOVES, EXPECTED_SEARCHES


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "abalone" / "static"
RUNNER = Path(__file__).with_name("wasm_parity.mjs")
NODE = shutil.which("node")
ENGINES = ("mt", "st", "scalar")
WASM_BUILT = all(
    (STATIC / "wasm" / filename).is_file()
    for filename in ("abalone_engine.wasm", "abalone_engine_st.wasm", "abalone_engine_st_scalar.wasm")
)
# Same position as NativeRegressionTests.test_three_on_two_push_ejects_outer_marble.
PUSH_TOKEN = "a1b,a2b,a3b,a4b,a5b,b1b,e5b,e6b,e7b,e8w,e9w,h8w,h9w,i5w,i6w,i7w,i8w,i9w|0-0"
ZERO_WEIGHTS = [0.0] * len(FEATURE_ORDER)
ISOLATION_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
}


def layout_board(layout):
    board = Board()
    board.setup_layout(layout)
    return board


def board_cells(board):
    return [board.cells[pos] for pos in ORDERED_VALID_POSITIONS]


def ordered_weights(weights):
    return [weights[feature] for feature in FEATURE_ORDER]


def evaluation_case(case_id, op, board, player, weights):
    return dict(
        id=case_id, op=op, cells=board_cells(board), player=player, weights=weights,
        black_score=board.score[BLACK], white_score=board.score[WHITE],
    )


def search_options(depth, *, max_quiescence_depth=0, tie_break="lexicographic", **overrides):
    return dict(
        depth=depth, max_quiescence_depth=max_quiescence_depth, tie_break=tie_break,
        **{
            "time_budget_ms": None,
            "remaining_game_moves": None,
            "avoid_move": None,
            "root_candidate_limit": 0,
            **overrides,
        },
    )


def search_case(case_id, board, player, weights, options, *, check_immediate_win=False):
    return dict(
        evaluation_case(case_id, "search", board, player, weights),
        **options, check_immediate_win=check_immediate_win, force_serial=False,
    )


class StaticHostingTests(unittest.TestCase):
    def test_agents_json_matches_registry(self):
        path = STATIC / "agents.json"
        self.assertTrue(path.is_file(), f"Missing agent export at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["feature_order"], list(FEATURE_ORDER))
        agents = {agent["id"]: agent for agent in data["agents"]}
        self.assertEqual(len(agents), len(data["agents"]))
        self.assertEqual(agents.keys(), {agent.id for agent in ALL_AGENTS})
        for key in ("default_black_ai_id", "default_white_ai_id"):
            self.assertIn(data[key], agents)
        for agent in ALL_AGENTS:
            with self.subTest(agent=agent.id):
                exported = agents[agent.id]
                for field in ("id", "label", "owner", "default_depth", "tie_break", "max_quiescence_depth"):
                    self.assertEqual(exported[field], getattr(agent, field), msg=field)
                self.assertEqual(len(exported["weights"]), 9)
                weights = get_agent_weights(agent.id)
                for feature, weight in zip(FEATURE_ORDER, exported["weights"], strict=True):
                    self.assertAlmostEqual(weight, weights[feature], msg=feature)

    def test_vercel_json_enforces_coop_coep_and_wasm_mime(self):
        config = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
        self.assertEqual(config["outputDirectory"], "abalone/static")
        for path in ("/", "/agents.json", "/wasm/abalone_engine.wasm", "/wasm/abalone_engine_st.wasm",
                     "/wasm/abalone_engine_st_scalar.wasm"):
            with self.subTest(path=path):
                headers = {
                    header["key"].lower(): header["value"]
                    for rule in config["headers"]
                    if re.fullmatch(rule["source"], path)
                    for header in rule["headers"]
                }
                for name, expected in ISOLATION_HEADERS.items():
                    self.assertEqual(headers.get(name.lower()), expected, msg=name)
                if path.endswith(".wasm"):
                    self.assertEqual(headers.get("content-type"), "application/wasm")

    @unittest.skipUnless(WASM_BUILT, "Both compiled Wasm bundles are required")
    def test_server_serves_wasm_and_isolation_headers(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, content_type in (
                    ("/", "text/html"),
                    ("/agents.json", "application/json"),
                    ("/wasm/abalone_engine.wasm", "application/wasm"),
                    ("/wasm/abalone_engine_st.wasm", "application/wasm"),
                    ("/wasm/abalone_engine_st_scalar.wasm", "application/wasm"),
                ):
                    with self.subTest(path=path), closing(http.client.HTTPConnection(*server.server_address, timeout=5)) as connection:
                        connection.request("GET", path)
                        with connection.getresponse() as response:
                            self.assertEqual(response.status, 200)
                            self.assertEqual(response.headers.get_content_type(), content_type)
                            for name, expected in ISOLATION_HEADERS.items():
                                self.assertEqual(response.getheader(name), expected, msg=name)
                            body = response.read()
                            self.assertTrue(body)
                            if content_type == "application/wasm":
                                self.assertEqual(response.getheader("Content-Type"), "application/wasm")
                                self.assertTrue(body.startswith(b"\x00asm"))

                # Send raw paths, including one that would reach run.py without containment checks.
                for path in ("/../run.py", "/../../run.py"):
                    with self.subTest(path=path), closing(http.client.HTTPConnection(*server.server_address, timeout=5)) as connection:
                        connection.request("GET", path)
                        with connection.getresponse() as response:
                            self.assertEqual(response.status, 404)
            finally:
                server.shutdown()
                thread.join()


@unittest.skipUnless(NODE and WASM_BUILT, "Node.js and all compiled Wasm bundles are required")
class WasmParityTests(unittest.TestCase):
    def run_cases(self, cases):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                process = subprocess.run(
                    [NODE, str(RUNNER), "--mode", engine], cwd=ROOT, encoding="utf-8",
                    input=json.dumps({"mode": engine, "cases": cases}),
                    capture_output=True, timeout=60,
                )
                self.assertEqual(process.returncode, 0, msg=process.stderr)
                self.assertNotRegex(process.stderr, r"(?i)stack overflow|out of memory|\boom\b")
                response = json.loads(process.stdout)
                self.assertEqual(response["mode"], engine)
                self.assertIs(response["threaded"], engine == "mt")
                self.assertEqual(response["result_struct_size"], 40)
                self.assertEqual(response["candidate_struct_size"], 24)
                self.assertEqual(len(response["results"]), len(cases))
                yield engine, [
                    dict(result, id=case["id"])
                    for case, result in zip(cases, response["results"], strict=True)
                ]

    def decode_move(self, payload):
        if payload is None:
            return None
        move = Move.from_canonical(
            tuple(ORDERED_VALID_POSITIONS[index] for index in payload["marbles"]),
            DIRECTIONS[payload["dir_idx"]],
        )
        self.assertEqual(payload["count"], move.count)
        self.assertIs(payload["is_inline"], move.is_inline)
        self.assertEqual(payload["notation"], move.to_notation())
        return move

    def assert_completed_search(self, wasm, move, score, depth):
        self.assertEqual(self.decode_move(wasm["move"]), move)
        self.assertEqual(wasm["score"], score)
        self.assertEqual(wasm["completed_depth"], depth)
        self.assertIs(wasm["timed_out"], False)
        self.assertGreaterEqual(wasm["elapsed_ms"], 0)

    def test_wasm_mt_and_st_parity_with_native(self):
        for check in (
            self.check_move_generation,
            self.check_apply_move,
            self.check_evaluation,
            self.check_search,
            self.check_deep_search_and_timeout_stability,
        ):
            with self.subTest(check=check.__name__):
                check()

    def check_move_generation(self):
        cases = []
        expected = {}
        for (layout, player), fixture in EXPECTED_MOVES.items():
            board = layout_board(layout)
            case_id = f"{layout}:{player}"
            cases.append(dict(id=case_id, op="legal_moves", cells=board_cells(board), player=player))
            expected[case_id] = native.generate_legal_moves(board, player)
            self.assertEqual([move.to_notation() for move in expected[case_id]], fixture, msg=case_id)

        for engine, results in self.run_cases(cases):
            for result in results:
                with self.subTest(engine=engine, case=result["id"]):
                    actual = [self.decode_move(move) for move in result["moves"]]
                    self.assertEqual(actual, expected[result["id"]])

    def check_apply_move(self):
        standard = layout_board("standard")
        push = Board.from_compact_token(PUSH_TOKEN)
        cases = []
        expected = {}
        for case_id, board, marbles, direction, legal in (
            ("inline", standard, "a1 b2 c3", (1, 1), True),
            ("broadside", standard, "c3 c4", (1, 0), True),
            ("push-off", push, "e5 e6 e7", (0, 1), True),
            ("illegal", standard, "a1", (0, 1), False),
        ):
            move = Move(tuple(map(str_to_pos, marbles.split())), direction)
            self.assertIs(board.is_legal_move(move, BLACK), legal, msg=case_id)
            if case_id == "push-off":
                self.assertEqual(move.to_notation(), "3:e5e8")
            cases.append(dict(
                id=case_id, op="apply_move", cells=board_cells(board), player=BLACK,
                scores=[board.score[BLACK], board.score[WHITE]],
                marbles=[POSITION_INDEX[pos] for pos in move.marbles], dir_idx=DIRECTION_INDEX[direction],
            ))
            child = board.copy()
            info = child.apply_move(move, BLACK) if legal else {"pushed": [], "pushoff": False}
            self.assertIs(info["pushoff"], case_id == "push-off")
            expected[case_id] = dict(
                id=case_id, legal=legal, cells=board_cells(child), pushoff=info["pushoff"],
                scores=[child.score[BLACK], child.score[WHITE]],
                pushed=[POSITION_INDEX[str_to_pos(pos)] for pos in info["pushed"]],
            )

        for engine, results in self.run_cases(cases):
            for result in results:
                with self.subTest(engine=engine, case=result["id"]):
                    self.assertEqual(result, expected[result["id"]])
                    self.assertIs(result["legal"], expected[result["id"]]["legal"])
                    if result["id"] == "push-off":
                        self.assertEqual(result["scores"], [1, 0])
                        self.assertIs(result["pushoff"], True)
                        self.assertEqual(len(result["pushed"]), 2)
                        self.assertEqual(result["cells"][POSITION_INDEX[str_to_pos("e8")]], BLACK)
                        self.assertEqual(result["cells"][POSITION_INDEX[str_to_pos("e9")]], WHITE)

    def check_evaluation(self):
        cases = []
        expected = {}
        weights = ordered_weights(DEFAULT_WEIGHTS)
        for (layout, player), fixture in EXPECTED_EVALUATIONS.items():
            board = layout_board(layout)
            case_id = f"{layout}:{player}"
            cases.append(evaluation_case(case_id, "evaluate", board, player, weights))
            expected[case_id] = native.evaluate_weighted(board, player, weights)
            self.assertAlmostEqual(expected[case_id], fixture, msg=case_id)

        push = Board.from_compact_token(PUSH_TOKEN)
        # A feature-only comparison cannot detect a missing or stale network.
        # Add the independent integer reference to the plain native evaluation.
        weights = ordered_weights(get_agent_weights("tournament-belgian-3"))
        blob = test_network.BLOB.read_bytes()
        features = native.require_available()._set_search_features(0)
        try:
            native.require_available()._set_search_features(features & ~test_network.SEARCH_NNUE)
            for index, board in enumerate([push, *(b for b, _ in test_network.random_boards(12))]):
                for player in (BLACK, WHITE):
                    key = f"network-{index}-{player}"
                    cases.append(evaluation_case(key, "evaluate", board, player, weights))
                    plain = native.evaluate_weighted(board, player, weights)
                    expected[key] = plain + test_network.reference(blob, board, player)
        finally:
            native.require_available()._set_search_features(features)
        for active, (feature, fixture) in enumerate(zip(FEATURE_ORDER, [0, 29, -4, -1, 5, 2, 3, 7, -1], strict=True)):
            one_hot = ZERO_WEIGHTS.copy()
            one_hot[active] = 1.0
            cases.append(evaluation_case(feature, "evaluate", push, BLACK, one_hot))
            expected[feature] = native.evaluate_weighted(push, BLACK, one_hot)
            self.assertEqual(expected[feature], fixture, msg=feature)

        for engine, results in self.run_cases(cases):
            for result in results:
                with self.subTest(engine=engine, case=result["id"]):
                    self.assertEqual(result["score"], expected[result["id"]])

    def check_search(self):
        cases = []
        expected = {}
        for (layout, player, agent_id, depth), fixture in EXPECTED_SEARCHES.items():
            board = layout_board(layout)
            agent = get_agent(agent_id)
            case_id = f"{layout}:{player}:{agent_id}"
            weights = ordered_weights(get_agent_weights(agent_id))
            options = search_options(depth, max_quiescence_depth=agent.max_quiescence_depth, tie_break=agent.tie_break)
            cases.append(search_case(case_id, board, player, weights, options))
            reference = search_best_move(board, player, agent, AgentConfig(depth=depth))
            self.assertEqual(reference.move.to_notation(), fixture["move"], msg=case_id)
            self.assertAlmostEqual(reference.score, fixture["score"], msg=case_id)
            self.assertEqual(reference.completed_depth, fixture["completed_depth"], msg=case_id)
            self.assertEqual(reference.decision_source, fixture["decision_source"], msg=case_id)
            native_result = native.search_weighted(board, player, weights, **options)
            expected[case_id] = (native_result["move"], native_result["score"], native_result["completed_depth"])

        # Both bundles can run the serial reference, including after a change
        # of the evaluating side. This also exercises cached network updates.
        network = get_agent("tournament-belgian-3")
        weights = ordered_weights(get_agent_weights(network.id))
        options = search_options(3, max_quiescence_depth=3, tie_break=network.tie_break)
        for layout in ("standard", "belgian_daisy", "german_daisy"):
            board = layout_board(layout)
            for player in (BLACK, WHITE):
                key = f"network-{layout}-{player}"
                cases.append(dict(search_case(key, board, player, weights, options), force_serial=True))
                reference = native._search_weighted_serial(board, player, weights, **options)
                expected[key] = (reference["move"], reference["score"], reference["completed_depth"])

        push = Board.from_compact_token(PUSH_TOKEN)
        options = search_options(2, max_quiescence_depth=2)
        cases.append(search_case("push-off", push, BLACK, ZERO_WEIGHTS, options))
        reference = native.search_weighted(push, BLACK, ZERO_WEIGHTS, **options)
        self.assertEqual(reference["move"].to_notation(), "3:e5e8")
        self.assertEqual(reference["score"], 1_000_000_001.0)
        self.assertEqual(reference["completed_depth"], 2)
        expected["push-off"] = (reference["move"], reference["score"], reference["completed_depth"])

        terminal = Board.from_compact_token(test_terminal_search.TerminalSearchTests.BOARD_TOKEN)
        agent = get_agent("baseline-balanced")
        weights = ordered_weights(DEFAULT_WEIGHTS)
        options = search_options(3, max_quiescence_depth=agent.max_quiescence_depth,
                                 tie_break=agent.tie_break, root_candidate_limit=5)
        cases.append(search_case("immediate-win", terminal, BLACK, weights, options, check_immediate_win=True))
        reference = search_best_move(terminal, BLACK, agent, AgentConfig(depth=3, root_candidate_limit=5))
        winning_moves = {"2:g7i9", "3:f6i9"}
        self.assertIn(reference.move.to_notation(), winning_moves)
        self.assertEqual(reference.score, 1_000_000_000.0)
        self.assertEqual(reference.completed_depth, 1)
        self.assertEqual(reference.nodes, 0)
        expected["immediate-win"] = (reference.move, reference.score, reference.completed_depth)

        standard = layout_board("standard")
        for policy in ("first", "lexicographic"):
            options = search_options(3, max_quiescence_depth=2, tie_break=policy)
            cases.append(search_case(policy, standard, BLACK, ZERO_WEIGHTS, options))
            reference = native.search_weighted(standard, BLACK, ZERO_WEIGHTS, **options)
            self.assertEqual(reference["score"], 0.0, msg=policy)
            self.assertEqual(reference["completed_depth"], 3, msg=policy)
            expected[policy] = (reference["move"], reference["score"], reference["completed_depth"])

        for engine, results in self.run_cases(cases):
            for result in results:
                with self.subTest(engine=engine, case=result["id"]):
                    self.assert_completed_search(result, *expected[result["id"]])
                    if result["id"] == "immediate-win":
                        self.assertEqual(result["nodes"], 0)
                        self.assertIn(self.decode_move(result["move"]).to_notation(), winning_moves)
                        self.assertCountEqual(
                            [(self.decode_move(entry["move"]).to_notation(), entry["score"], entry["depth"])
                             for entry in result["root_candidates"]],
                            [(move, 1_000_000_000.0, 1) for move in winning_moves],
                        )

    def check_deep_search_and_timeout_stability(self):
        board = layout_board("standard")
        agent = get_agent("tournament-standard")
        weights = ordered_weights(get_agent_weights(agent.id))
        options = search_options(4, max_quiescence_depth=agent.max_quiescence_depth, tie_break=agent.tie_break)
        depth_five_weights = ordered_weights(DEFAULT_WEIGHTS)
        depth_five_options = search_options(5)
        # Flat scores keep this test small and make the lexicographic winner
        # stable across worker schedules. Exercise a complete deep search,
        # including the handoff immediately after a real timeout.
        cap_options = search_options(25, time_budget_ms=5000, remaining_game_moves=80)
        expected = {
            4: native.search_weighted(board, BLACK, weights, **options),
            5: native.search_weighted(board, BLACK, depth_five_weights, **depth_five_options),
            25: native.search_weighted(board, BLACK, ZERO_WEIGHTS, **cap_options),
        }
        for depth, reference in expected.items():
            self.assertEqual(reference["completed_depth"], depth)
            self.assertFalse(reference["timed_out"])
        excluded = expected[25]["move"]
        restricted = native.search_weighted(
            board, BLACK, ZERO_WEIGHTS, **dict(cap_options, avoid_move=excluded),
        )
        self.assertTrue(restricted["avoidance_applied"])
        self.assertNotEqual(restricted["move"], excluded)
        avoid = dict(marbles=[POSITION_INDEX[pos] for pos in excluded.marbles],
                     dir_idx=DIRECTION_INDEX[excluded.direction], is_inline=excluded.is_inline)
        cases = [
            search_case("depth-4", board, BLACK, weights, options),
            search_case("depth-5", board, BLACK, depth_five_weights, depth_five_options),
            # Fast threaded builds can finish depth 12 within 50 ms. Stay below
            # the deep policy threshold (20), but force a real interruption.
            search_case("deadline", board, BLACK, weights, dict(options, depth=19, time_budget_ms=25)),
            search_case("depth-4-after-deadline", board, BLACK, weights, options),
            search_case("deep-deadline", board, BLACK, ordered_weights(get_agent_weights("tournament-belgian-3")),
                        dict(options, depth=25, time_budget_ms=75, remaining_game_moves=80)),
            search_case("complete-after-deep-deadline", board, BLACK, ZERO_WEIGHTS, cap_options),
            search_case("restricted", board, BLACK, ZERO_WEIGHTS, dict(cap_options, avoid_move=avoid)),
            search_case("unrestricted", board, BLACK, ZERO_WEIGHTS, cap_options),
            search_case("depth-5-after-deep-deadline", board, BLACK, depth_five_weights, depth_five_options),
        ]
        legal_moves = native.generate_legal_moves(board, BLACK)
        for engine, results in self.run_cases(cases):
            for case, result in zip(cases, results, strict=True):
                with self.subTest(engine=engine, case=result["id"]):
                    if result["id"] in ("deadline", "deep-deadline"):
                        self.assertIs(result["timed_out"], True)
                        self.assertLess(result["completed_depth"], case["depth"])
                        self.assertIn(self.decode_move(result["move"]), legal_moves)
                    else:
                        depth = case["depth"]
                        reference = restricted if case["id"] == "restricted" else expected[depth]
                        self.assertEqual(result["avoidance_applied"], case["id"] == "restricted")
                        self.assert_completed_search(result, reference["move"], reference["score"], depth)


if __name__ == "__main__":
    unittest.main()
