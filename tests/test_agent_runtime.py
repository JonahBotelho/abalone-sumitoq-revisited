import contextlib
import io
import os
import threading
import unittest
from unittest import mock

from abalone import native
from abalone.ai.agent import choose_move, choose_move_with_info
from abalone.ai.heuristics import evaluate_board
from abalone.ai.minimax import SearchResult
from abalone.ai.types import AgentConfig, AgentDefinition
from abalone.game.board import BLACK, WHITE, Board
from abalone.game.config import GameConfig, MODE_AVA, MODE_HVA
from abalone.eval.match import main as match_main
from abalone.game.session import GameSession
from abalone.ai.registry import get_agent
from abalone.native import generate_legal_moves

if not native.is_available():
    raise unittest.SkipTest("native extension not built")


class AgentRuntimeTests(unittest.TestCase):
    """Regression checks for opening randomness, time budgets, and AI selection."""

    def test_direct_choose_move_stays_deterministic_without_opening_context(self):
        board = Board()
        board.setup_standard()

        cfg = AgentConfig(depth=1)
        first = choose_move(board, BLACK, cfg)
        second = choose_move(board, BLACK, cfg)

        self.assertIsNotNone(first)
        self.assertEqual(first.to_notation(), second.to_notation())

    def test_ai_black_opening_move_uses_seeded_random_path(self):
        session_a = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=7)
        session_a.reset()
        first = session_a.apply_agent_move()

        session_b = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=7)
        session_b.reset()
        second = session_b.apply_agent_move()

        self.assertEqual(first["agent_id"], "default")
        self.assertEqual(first["search"]["decision_source"], "opening_random")
        self.assertTrue(first.get("ok"))
        self.assertEqual(first["notation"], second["notation"])

    def test_ai_black_opening_move_changes_with_different_seed(self):
        session_a = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=1)
        session_a.reset()
        first = session_a.apply_agent_move()

        session_b = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=2)
        session_b.reset()
        second = session_b.apply_agent_move()

        self.assertNotEqual(first["notation"], second["notation"])

    def test_opening_randomization_does_not_repeat_after_first_black_turn(self):
        session = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=11)
        session.reset()

        first = session.apply_agent_move()
        second = session.apply_agent_move()
        third = session.apply_agent_move()

        self.assertEqual(first["search"]["decision_source"], "opening_random")
        self.assertEqual(second["agent_id"], "default")
        self.assertNotEqual(third["search"]["decision_source"], "opening_random")

    def test_session_state_round_trips_selected_ai_ids(self):
        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                ai_depth=1,
                black_ai_id="kyle",
                white_ai_id="jonah",
            ),
            opening_seed=5,
        )
        session.reset()

        state = session.state_json()
        self.assertEqual(state["black_ai_id"], "kyle")
        self.assertEqual(state["white_ai_id"], "jonah")
        self.assertTrue(state["available_agents"])

        black_move = session.apply_agent_move()
        white_move = session.apply_agent_move()

        self.assertEqual(black_move["agent_id"], "kyle")
        self.assertEqual(white_move["agent_id"], "jonah")

    def test_session_state_round_trips_per_side_ai_depths(self):
        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                black_ai_depth=2,
                white_ai_depth=5,
                black_ai_id="kyle",
                white_ai_id="jonah",
            ),
            opening_seed=5,
        )
        session.reset()

        state = session.state_json()
        self.assertEqual(state["black_ai_depth"], 2)
        self.assertEqual(state["white_ai_depth"], 5)

    def test_available_agent_metadata_includes_quiescence_depth(self):
        session = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=5)
        session.reset()

        state = session.state_json()
        default_agent = next(agent for agent in state["available_agents"] if agent["id"] == "default")

        self.assertIn("max_quiescence_depth", default_agent)
        self.assertEqual(default_agent["max_quiescence_depth"], 0)

    def test_session_uses_agent_default_depth_when_global_override_is_unset(self):
        board = Board()
        board.clear()
        board.cells[(4, 5)] = BLACK
        board.cells[(8, 9)] = WHITE

        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                ai_depth=None,
                black_ai_id="kyle",
                white_ai_id="abdullah",
            ),
            opening_seed=3,
        )
        session.board = board
        session.current_player = WHITE
        session.started = True

        result = session.apply_agent_move()
        self.assertTrue(result.get("ok"))
        self.assertEqual(result["agent_id"], "abdullah")
        self.assertEqual(result["search"]["depth"], get_agent("abdullah").default_depth)

    def test_session_uses_per_side_depth_overrides_before_global_depth(self):
        recorded_depths = []

        def fake_choose(board, player, config=None, agent=None):
            recorded_depths.append((player, config.depth))
            move = generate_legal_moves(board, player)[0]
            return SearchResult(
                move=move,
                score=0.0,
                nodes=0,
                elapsed_ms=0.0,
                depth=config.depth,
                completed_depth=0,
                decision_source="test",
                timed_out=False,
                time_budget_ms=config.time_budget_ms,
                agent_id=agent.id,
                agent_label=agent.label,
            )

        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                ai_depth=1,
                black_ai_id="kyle",
                white_ai_id="abdullah",
            ),
            opening_seed=3,
            agent_depth_overrides={BLACK: 2, WHITE: 6},
        )
        session.reset()

        with mock.patch("abalone.game.session.choose_move_with_info", side_effect=fake_choose):
            black_move = session.apply_agent_move()
            white_move = session.apply_agent_move()

        self.assertTrue(black_move.get("ok"))
        self.assertTrue(white_move.get("ok"))
        self.assertEqual(recorded_depths, [(BLACK, 2), (WHITE, 6)])
        self.assertEqual(black_move["search"]["depth"], 2)
        self.assertEqual(white_move["search"]["depth"], 6)

    def test_session_uses_per_side_config_depths_before_global_depth(self):
        recorded_depths = []

        def fake_choose(board, player, config=None, agent=None):
            recorded_depths.append((player, config.depth))
            move = generate_legal_moves(board, player)[0]
            return SearchResult(
                move=move,
                score=0.0,
                nodes=0,
                elapsed_ms=0.0,
                depth=config.depth,
                completed_depth=0,
                decision_source="test",
                timed_out=False,
                time_budget_ms=config.time_budget_ms,
                agent_id=agent.id,
                agent_label=agent.label,
            )

        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                ai_depth=1,
                black_ai_depth=0,
                white_ai_depth=4,
                black_ai_id="kyle",
                white_ai_id="abdullah",
            ),
            opening_seed=3,
        )
        session.reset()

        with mock.patch("abalone.game.session.choose_move_with_info", side_effect=fake_choose):
            black_move = session.apply_agent_move()
            white_move = session.apply_agent_move()

        self.assertTrue(black_move.get("ok"))
        self.assertTrue(white_move.get("ok"))
        self.assertEqual(recorded_depths, [(BLACK, 0), (WHITE, 4)])
        self.assertEqual(black_move["search"]["depth"], 0)
        self.assertEqual(white_move["search"]["depth"], 4)

    def test_same_agent_can_play_with_different_per_side_depths(self):
        recorded_depths = []

        def fake_choose(board, player, config=None, agent=None):
            recorded_depths.append((player, agent.id, config.depth))
            move = generate_legal_moves(board, player)[0]
            return SearchResult(
                move=move,
                score=0.0,
                nodes=0,
                elapsed_ms=0.0,
                depth=config.depth,
                completed_depth=0,
                decision_source="test",
                timed_out=False,
                time_budget_ms=config.time_budget_ms,
                agent_id=agent.id,
                agent_label=agent.label,
            )

        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                black_ai_depth=2,
                white_ai_depth=5,
                black_ai_id="kyle",
                white_ai_id="kyle",
            ),
            opening_seed=3,
        )
        session.reset()

        with mock.patch("abalone.game.session.choose_move_with_info", side_effect=fake_choose):
            session.apply_agent_move()
            session.apply_agent_move()

        self.assertEqual(
            recorded_depths,
            [(BLACK, "kyle", 2), (WHITE, "kyle", 5)],
        )

    def test_session_caps_search_depth_to_remaining_game_moves(self):
        board = Board()
        board.setup_standard()

        session = GameSession(
            config=GameConfig(
                mode=MODE_AVA,
                ai_depth=6,
                max_moves=80,
                white_ai_id="default",
            ),
            opening_seed=3,
        )
        session.board = board
        session.current_player = WHITE
        session.move_history = [{} for _ in range(78)]
        session.started = True

        result = session.apply_agent_move()

        self.assertTrue(result.get("ok"))
        self.assertEqual(result["search"]["depth"], 2)
        self.assertEqual(result["search"]["completed_depth"], 2)

    def test_hva_uses_only_ai_controlled_side_selection(self):
        session = GameSession(
            config=GameConfig(
                mode=MODE_HVA,
                human_side=BLACK,
                ai_depth=1,
                black_ai_id="kyle",
                white_ai_id="abdullah",
            ),
            opening_seed=3,
        )
        session.reset()

        state = session.state_json()
        human_move = state["legal_moves"][0]
        self.assertTrue(session.apply_human_move(human_move).get("ok"))

        ai_move = session.apply_agent_move()
        self.assertEqual(ai_move["agent_id"], "abdullah")

    def test_hva_uses_only_ai_controlled_side_depth(self):
        recorded_depths = []

        def fake_choose(board, player, config=None, agent=None):
            recorded_depths.append((player, config.depth))
            move = generate_legal_moves(board, player)[0]
            return SearchResult(
                move=move,
                score=0.0,
                nodes=0,
                elapsed_ms=0.0,
                depth=config.depth,
                completed_depth=0,
                decision_source="test",
                timed_out=False,
                time_budget_ms=config.time_budget_ms,
                agent_id=agent.id,
                agent_label=agent.label,
            )

        session = GameSession(
            config=GameConfig(
                mode=MODE_HVA,
                human_side=BLACK,
                ai_depth=1,
                black_ai_depth=0,
                white_ai_depth=4,
                black_ai_id="kyle",
                white_ai_id="abdullah",
            ),
            opening_seed=3,
        )
        session.reset()

        state = session.state_json()
        self.assertTrue(session.apply_human_move(state["legal_moves"][0]).get("ok"))

        with mock.patch("abalone.game.session.choose_move_with_info", side_effect=fake_choose):
            ai_move = session.apply_agent_move()

        self.assertTrue(ai_move.get("ok"))
        self.assertEqual(recorded_depths, [(WHITE, 4)])
        self.assertEqual(ai_move["search"]["depth"], 4)

    def test_search_rejects_unweighted_evaluator(self):
        board = Board()
        board.setup_standard()
        agent = AgentDefinition(
            id="unweighted",
            label="Unweighted",
            owner="Test",
            evaluator=lambda board, player: 0.0,
            default_depth=1,
        )

        with self.assertRaisesRegex(
            ValueError,
            r"^AI agent 'unweighted' evaluator must expose heuristic weights for native search\.$",
        ):
            choose_move_with_info(board, WHITE, agent=agent)

    def test_direct_search_caps_depth_to_remaining_game_moves(self):
        board = Board()
        board.setup_standard()

        result = choose_move_with_info(
            board,
            WHITE,
            agent=get_agent("default"),
            config=AgentConfig(depth=5, remaining_game_moves=2, is_opening_turn=False),
        )

        self.assertTrue(board.is_legal_move(result.move, WHITE))
        self.assertEqual(result.depth, 2)
        self.assertEqual(result.completed_depth, 2)

    def test_quiescence_depth_from_agent_definition_can_be_overridden_to_zero(self):
        board = Board.from_compact_token(
            "a2b,a3b,a4b,a5b,b1b,b2b,b4b,b5b,b6b,c3b,c4b,c6b,d3b,d4b,"
            "e3w,e5w,f3w,g9w,h4w,h5w,h6w,h7w,h8w,i5w,i6w,i7w,i8w,i9w|0-0"
        )
        plain_agent = AgentDefinition(
            id="plain",
            label="Plain",
            owner="Test",
            evaluator=evaluate_board,
            default_depth=1,
            max_quiescence_depth=0,
        )
        quiet_agent = AgentDefinition(
            id="quiet",
            label="Quiet",
            owner="Test",
            evaluator=evaluate_board,
            default_depth=1,
            max_quiescence_depth=4,
        )

        plain = choose_move_with_info(
            board,
            WHITE,
            agent=plain_agent,
            config=AgentConfig(depth=1, is_opening_turn=False),
        )
        quiet = choose_move_with_info(
            board,
            WHITE,
            agent=quiet_agent,
            config=AgentConfig(depth=1, is_opening_turn=False),
        )
        override_disabled = choose_move_with_info(
            board,
            WHITE,
            agent=quiet_agent,
            config=AgentConfig(depth=1, is_opening_turn=False, max_quiescence_depth=0),
        )

        self.assertTrue(board.is_legal_move(plain.move, WHITE))
        self.assertTrue(board.is_legal_move(quiet.move, WHITE))
        self.assertGreater(plain.score, quiet.score)
        self.assertGreater(quiet.nodes, plain.nodes)
        self.assertTrue(board.is_legal_move(override_disabled.move, WHITE))
        self.assertEqual(override_disabled.move.to_notation(), plain.move.to_notation())
        self.assertEqual(override_disabled.score, plain.score)

    def test_native_root_worker_default_tracks_low_core_hosts(self):
        native_ext = native.require_available()

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ABALONE_NATIVE_ROOT_THREADS", None)
            self.assertEqual(native_ext._resolve_root_worker_count(20, 1), 0)
            self.assertEqual(native_ext._resolve_root_worker_count(20, 2), 1)

    def test_native_root_worker_default_uses_most_cores_on_high_core_hosts(self):
        native_ext = native.require_available()

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ABALONE_NATIVE_ROOT_THREADS", None)
            self.assertEqual(native_ext._resolve_root_worker_count(100, 20), 19)
            self.assertEqual(native_ext._resolve_root_worker_count(100, 64), 32)
            self.assertEqual(native_ext._resolve_root_worker_count(20, 32), 19)

    def test_native_root_worker_env_override_takes_precedence(self):
        native_ext = native.require_available()

        with mock.patch.dict(os.environ, {"ABALONE_NATIVE_ROOT_THREADS": "7"}, clear=False):
            self.assertEqual(native_ext._resolve_root_worker_count(20, 32), 7)

    def test_native_root_worker_count_clamps_to_available_root_moves(self):
        native_ext = native.require_available()

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ABALONE_NATIVE_ROOT_THREADS", None)
            self.assertEqual(native_ext._resolve_root_worker_count(5, 32), 4)

    def test_selective_search_prunes_without_losing_depth(self):
        native_ext = native.require_available()
        board = Board()
        board.setup_layout("belgian_daisy")
        agent = get_agent("tournament-belgian-1")
        config = AgentConfig(depth=6, is_opening_turn=False)

        previous = native_ext._set_search_features(0)
        self.addCleanup(native_ext._set_search_features, previous)
        full = choose_move_with_info(board.copy(), BLACK, agent=agent, config=config)
        native_ext._set_search_features(previous)
        pruned = choose_move_with_info(board.copy(), BLACK, agent=agent, config=config)

        self.assertNotEqual(previous, 0)
        self.assertEqual(pruned.completed_depth, full.completed_depth)
        self.assertLess(pruned.nodes, full.nodes)
        self.assertTrue(board.is_legal_move(pruned.move, BLACK))

    def test_untimed_threaded_search_repeats_across_worker_counts(self):
        # Selective search makes a root move's value depend on its window and worker state,
        # so untimed root splitting must give every move the same start whoever runs it.
        import random

        positions = []
        for layout, agent_id in (("standard", "tournament-standard"), ("belgian_daisy", "tournament-belgian-1"),
                                 ("german_daisy", "tournament-german-1")):
            for seed in range(3):
                rng = random.Random(seed)
                board = Board()
                board.setup_layout(layout)
                player = BLACK
                for _ in range(12 + 4 * seed):
                    board.apply_move(rng.choice(generate_legal_moves(board, player)), player)
                    player = WHITE if player == BLACK else BLACK
                positions.append((board, player, get_agent(agent_id)))

        def run_all(workers):
            with mock.patch.dict(os.environ, {"ABALONE_NATIVE_ROOT_THREADS": str(workers)}, clear=False):
                return [
                    (result.move.to_notation(), result.score)
                    for result in (
                        choose_move_with_info(board.copy(), player, agent=agent,
                                              config=AgentConfig(depth=6, is_opening_turn=False))
                        for board, player, agent in positions
                    )
                ]

        expected = run_all(2)
        for workers in (3, 4, 2):
            with self.subTest(workers=workers):
                self.assertEqual(run_all(workers), expected)

    def test_threaded_native_search_matches_serial_native_reference(self):
        # The serial reference is plain alpha-beta, so compare without null-move and LMR.
        native_ext = native.require_available()
        self.addCleanup(native_ext._set_search_features, native_ext._set_search_features(0))
        board_token = (
            "a1b,a2b,a3b,a5b,b1b,b2b,b3b,b4b,b5b,b6b,c3b,d4b,d5b,e5b,"
            "f5w,g4w,g5w,g7w,h4w,h5w,h6w,h7w,h8w,h9w,i5w,i7w,i8w,i9w|0-0"
        )
        fixtures = [
            ("standard_black", "standard", None, BLACK, "default"),
            ("german_black", "german_daisy", None, BLACK, "jonah"),
            ("mid_white", None, board_token, WHITE, "default"),
        ]

        for name, layout, token, player, agent_id in fixtures:
            for depth in (2, 4, 6):
                with self.subTest(case=name, depth=depth):
                    if token is not None:
                        board = Board.from_compact_token(token)
                    else:
                        board = Board()
                        board.setup_layout(layout)
                    agent = get_agent(agent_id)
                    config = AgentConfig(depth=depth, is_opening_turn=False)

                    with mock.patch(
                        "abalone.ai.minimax.native_search_weighted",
                        new=native._search_weighted_serial,
                    ):
                        expected = choose_move_with_info(
                            board.copy(),
                            player,
                            agent=agent,
                            config=config,
                        )
                    actual = choose_move_with_info(
                        board.copy(),
                        player,
                        agent=agent,
                        config=config,
                    )

                    self.assertAlmostEqual(actual.score, expected.score)
                    self.assertEqual(actual.completed_depth, expected.completed_depth)
                    self.assertEqual(actual.decision_source, expected.decision_source)
                    if actual.move.to_notation() != expected.move.to_notation():
                        candidate_config = AgentConfig(
                            depth=depth,
                            is_opening_turn=False,
                            root_candidate_limit=32,
                        )
                        with mock.patch(
                            "abalone.ai.minimax.native_search_weighted",
                            new=native._search_weighted_serial,
                        ):
                            reference = choose_move_with_info(
                                board.copy(),
                                player,
                                agent=agent,
                                config=candidate_config,
                            )
                        self.assertIsNotNone(reference.root_candidates)
                        top_score = reference.root_candidates[0]["score"]
                        top_moves = {
                            candidate["notation"]
                            for candidate in reference.root_candidates
                            if candidate["score"] == top_score
                        }
                        self.assertIn(actual.move.to_notation(), top_moves)
                    else:
                        self.assertEqual(actual.move.to_notation(), expected.move.to_notation())

    def test_native_search_completes_from_multiple_python_threads(self):
        board_token = (
            "a1b,a2b,a3b,a5b,b1b,b2b,b3b,b4b,b5b,b6b,c3b,d4b,d5b,e5b,"
            "f5w,g4w,g5w,g7w,h4w,h5w,h6w,h7w,h8w,h9w,i5w,i7w,i8w,i9w|0-0"
        )
        start_gate = threading.Event()
        moves = []
        errors = []

        def worker():
            board = Board.from_compact_token(board_token)
            try:
                start_gate.wait()
                result = choose_move_with_info(
                    board,
                    WHITE,
                    agent=get_agent("default"),
                    config=AgentConfig(depth=2, is_opening_turn=False),
                )
                moves.append(result.move.to_notation())
            except Exception as exc:  # pragma: no cover - surfaced by assertion below
                errors.append(str(exc))

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        start_gate.set()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(moves), 3)
        self.assertEqual(len(set(moves)), 1)

    def test_native_search_timeout_still_returns_legal_move(self):
        board = Board.from_compact_token(
            "a2b,a3b,a4b,a5b,b1b,b2b,b4b,b5b,b6b,c3b,c4b,c6b,d3b,d4b,"
            "e3w,e5w,f3w,g9w,h4w,h5w,h6w,h7w,h8w,i5w,i6w,i7w,i8w,i9w|0-0"
        )

        result = choose_move_with_info(
            board,
            WHITE,
            agent=get_agent("default"),
            config=AgentConfig(depth=4, is_opening_turn=False, time_budget_ms=1),
        )

        self.assertIsNotNone(result.move)
        self.assertTrue(board.is_legal_move(result.move, WHITE))
        self.assertGreaterEqual(result.completed_depth, 0)
        self.assertGreaterEqual(result.elapsed_ms, 0.0)

    def test_native_quiescence_does_not_run_when_no_game_moves_remain(self):
        board = Board.from_compact_token(
            "a2b,a3b,a4b,a5b,b1b,b2b,b4b,b5b,b6b,c3b,c4b,c6b,d3b,d4b,"
            "e3w,e5w,f3w,g9w,h4w,h5w,h6w,h7w,h8w,i5w,i6w,i7w,i8w,i9w|0-0"
        )
        quiet_agent = AgentDefinition(
            id="quiet",
            label="Quiet",
            owner="Test",
            evaluator=evaluate_board,
            default_depth=1,
            max_quiescence_depth=10,
        )
        plain_agent = AgentDefinition(
            id="plain",
            label="Plain",
            owner="Test",
            evaluator=evaluate_board,
            default_depth=1,
            max_quiescence_depth=0,
        )
        config = AgentConfig(depth=1, is_opening_turn=False, remaining_game_moves=1)

        quiet = choose_move_with_info(board, WHITE, agent=quiet_agent, config=config)
        plain = choose_move_with_info(board, WHITE, agent=plain_agent, config=config)

        self.assertEqual(quiet.move.to_notation(), plain.move.to_notation())
        self.assertAlmostEqual(quiet.score, plain.score)
        self.assertEqual(quiet.completed_depth, plain.completed_depth)
        self.assertEqual(quiet.decision_source, plain.decision_source)

    def test_repetition_avoidance_breaks_loop(self):
        session = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=3)
        session.reset()

        board = session.board
        session.current_player = BLACK
        session.started = True

        black_moves = generate_legal_moves(board, BLACK)
        white_moves = generate_legal_moves(board, WHITE)
        self.assertGreaterEqual(len(black_moves), 2)
        self.assertGreaterEqual(len(white_moves), 1)

        baseline = choose_move_with_info(
            board,
            BLACK,
            agent=get_agent("default"),
            config=AgentConfig(depth=1, is_opening_turn=False),
        )
        move_a = baseline.move
        move_b = white_moves[0]
        snapshot = board.copy()
        session.move_history = [
            {"move": move_a, "player": BLACK, "snapshot": snapshot},
            {"move": move_b, "player": WHITE, "snapshot": board.copy()},
        ]

        result = session.apply_agent_move()
        self.assertTrue(result.get("ok"))
        self.assertNotEqual(result["notation"], move_a.to_notation())
        self.assertEqual(result["search"]["decision_source"], "repeat_avoidance")

    def test_two_move_cycle_avoidance_breaks_loop(self):
        session = GameSession(config=GameConfig(mode=MODE_AVA, ai_depth=1), opening_seed=3)
        session.reset()

        board = session.board
        session.current_player = BLACK
        session.started = True

        black_moves = generate_legal_moves(board, BLACK)
        white_moves = generate_legal_moves(board, WHITE)
        self.assertGreaterEqual(len(black_moves), 2)
        self.assertGreaterEqual(len(white_moves), 2)

        move_a1 = black_moves[0]
        move_a2 = black_moves[1]
        move_b1 = white_moves[0]
        move_b2 = white_moves[1]

        snapshot = board.copy()
        session.move_history = [
            {"move": move_a1, "player": BLACK, "snapshot": snapshot},
            {"move": move_b1, "player": WHITE, "snapshot": board.copy()},
            {"move": move_a2, "player": BLACK, "snapshot": board.copy()},
            {"move": move_b2, "player": WHITE, "snapshot": board.copy()},
        ]

        result = session.apply_agent_move()
        self.assertTrue(result.get("ok"))
        self.assertNotEqual(result["notation"], move_a2.to_notation())
        self.assertEqual(result["search"]["decision_source"], "repeat_avoidance")

    def test_match_mode_is_deterministic_with_fixed_seed(self):
        argv = [
            "--black-ai", "default",
            "--white-ai", "kyle",
            "--rounds", "1",
            "--depth", "1",
            "--move-time-s", "5",
            "--max-moves", "10",
            "--seed", "9",
        ]
        outputs = []
        # Equal scores are broken by cumulative turn time, which varies between runs.
        with (
            mock.patch("abalone.eval.match.resolve_worker_count", return_value=1),
            mock.patch.object(GameSession, "_now_us", return_value=1_000_000),
        ):
            for _ in range(2):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    match_main(argv)
                outputs.append(stdout.getvalue())

        output, repeated_output = outputs
        self.assertEqual(output, repeated_output)
        self.assertIn("Completed 1 round(s), 2 game(s).", output)
        self.assertIn("default:", output)
        self.assertIn("kyle:", output)

    def test_match_summary_counts_partial_search_sources(self):
        fake_game = {
            "winner": BLACK,
            "reason": "max_moves",
            "history": [
                {
                    "agent_id": "default",
                    "duration_ms": 10,
                    "search": {"completed_depth": 0, "decision_source": "timeout_fallback_partial"},
                },
                {
                    "agent_id": "kyle",
                    "duration_ms": 12,
                    "search": {"completed_depth": 1, "decision_source": "search"},
                },
                {
                    "agent_id": "default",
                    "duration_ms": 11,
                    "search": {"completed_depth": 1, "decision_source": "timeout_partial"},
                },
            ],
            "score": {BLACK: 2, WHITE: 1},
            "black_ai_id": "default",
            "white_ai_id": "kyle",
        }

        with mock.patch("abalone.eval.match.resolve_worker_count", return_value=1):
            with mock.patch("abalone.eval.match._run_game", side_effect=[fake_game, fake_game]):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    match_main(
                        [
                            "--black-ai", "default",
                            "--white-ai", "kyle",
                            "--rounds", "1",
                            "--depth", "1",
                        ]
                    )

        output = stdout.getvalue()
        self.assertIn("partial_searches=4", output)
        self.assertIn("kyle: W=0 L=2 D=0 captures=2 partial_searches=0", output)

    def test_match_mode_updates_progress_display(self):
        first_game = {
            "winner": BLACK,
            "reason": "max_moves",
            "history": [],
            "score": {BLACK: 2, WHITE: 1},
            "black_ai_id": "default",
            "white_ai_id": "kyle",
        }
        second_game = {
            "winner": WHITE,
            "reason": "max_moves",
            "history": [],
            "score": {BLACK: 1, WHITE: 3},
            "black_ai_id": "kyle",
            "white_ai_id": "default",
        }
        progress = mock.Mock()

        with mock.patch("abalone.eval.match.resolve_worker_count", return_value=1):
            with mock.patch("abalone.eval.match._run_game", side_effect=[first_game, second_game]):
                with mock.patch("abalone.eval.match._MatchProgressDisplay", return_value=progress) as display_cls:
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        match_main(
                            [
                                "--black-ai", "default",
                                "--white-ai", "kyle",
                                "--rounds", "1",
                                "--depth", "1",
                            ]
                        )

        display_cls.assert_called_once_with(game_count=2, worker_count=1)
        progress.start.assert_called_once_with()
        progress.finish.assert_called_once_with()
        self.assertEqual(progress.update.call_count, 2)
        self.assertEqual(progress.update.call_args_list[0].args, (1, first_game))
        self.assertEqual(progress.update.call_args_list[1].args, (2, second_game))

    def test_match_rejects_out_of_range_depth(self):
        for depth in ("0", "26"):
            with self.subTest(depth=depth), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    match_main(["--black-ai", "default", "--white-ai", "kyle", "--depth", depth])
                self.assertEqual(error.exception.code, 2)

    def test_match_mode_passes_jobs_to_parallel_scheduler(self):
        games = [
            {
                "index": 0,
                "winner": BLACK,
                "reason": "max_moves",
                "history": [],
                "score": {BLACK: 2, WHITE: 1},
                "black_ai_id": "default",
                "white_ai_id": "kyle",
            },
            {
                "index": 1,
                "winner": WHITE,
                "reason": "max_moves",
                "history": [],
                "score": {BLACK: 1, WHITE: 3},
                "black_ai_id": "kyle",
                "white_ai_id": "default",
            },
        ]

        with mock.patch("abalone.eval.match.resolve_worker_count", return_value=2) as resolve_count:
            with mock.patch("abalone.eval.match._run_scheduled_matches", return_value=games) as run_matches:
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    match_main(
                        [
                            "--black-ai", "default",
                            "--white-ai", "kyle",
                            "--rounds", "1",
                            "--depth", "25",
                            "--jobs", "4",
                        ]
                    )

        resolve_count.assert_called_once_with(4, 2)
        scheduled_games, worker_count, _progress = run_matches.call_args.args
        self.assertEqual([game["depth"] for game in scheduled_games], [25, 25])
        self.assertEqual(worker_count, 2)
        self.assertEqual(len(scheduled_games), 2)
        self.assertEqual(scheduled_games[0]["black_ai_id"], "default")
        self.assertEqual(scheduled_games[0]["white_ai_id"], "kyle")
        self.assertEqual(scheduled_games[1]["black_ai_id"], "kyle")
        self.assertEqual(scheduled_games[1]["white_ai_id"], "default")


if __name__ == "__main__":
    unittest.main()
