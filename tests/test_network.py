import random
import re
import struct
import unittest
from pathlib import Path

from abalone import _native, native
from abalone.ai.heuristics import FEATURE_ORDER
from abalone.ai.network import network_fingerprint
from abalone.ai.registry import ALL_AGENTS, get_agent
from abalone.game.board import BLACK, WHITE, ORDERED_VALID_POSITIONS, Board
from abalone.native import _encode_board_cells, generate_legal_moves

ROOT = Path(__file__).resolve().parents[1]
BLOB = ROOT / "abalone" / "ai" / "networks" / "tournament-belgian-3.bin"
HEADER = ROOT / "abalone" / "_native_src" / "network.h"
SEARCH_NNUE = 4096


def agent_weights(agent_id):
    agent = get_agent(agent_id)
    return [agent.evaluator.weights[name] for name in FEATURE_ORDER]


def reference(blob, board, player):
    """Integer reference for the engine's network term, read straight from the blob."""
    hidden = struct.unpack_from("<I", blob, 8)[0]
    scale = struct.unpack_from("<d", blob, 12)[0]
    offset = 20 + 8 * 9
    count = 2 * 61 * hidden
    inputs = struct.unpack_from(f"<{count}h", blob, offset)
    offset += 2 * count
    bias = struct.unpack_from(f"<{hidden}h", blob, offset)
    offset += 2 * hidden
    output = struct.unpack_from(f"<{hidden}h", blob, offset)
    output_bias = struct.unpack_from("<i", blob, offset + 2 * hidden)[0]
    acc = list(bias)
    for cell, pos in enumerate(ORDERED_VALID_POSITIONS):
        value = board.cells[pos]
        if value == 0:
            continue
        side = 0 if value == player else 1
        row = (side * 61 + cell) * hidden
        for unit in range(hidden):
            acc[unit] += inputs[row + unit]
    total = output_bias + sum(min(max(a, 0), 127) * o for a, o in zip(acc, output))
    return total * scale


def random_boards(count):
    rng = random.Random(7)
    for index in range(count):
        board = Board()
        board.setup_layout(("standard", "belgian_daisy", "german_daisy")[index % 3])
        player = BLACK
        for _ in range(rng.randint(0, 60)):
            moves = generate_legal_moves(board, player)
            if not moves or max(board.score.values()) >= 6:
                break
            board.apply_move(rng.choice(moves), player)
            player = WHITE if player == BLACK else BLACK
        yield board, player


class NetworkTests(unittest.TestCase):
    def setUp(self):
        _native._set_nnue(True)
        self.features = _native._set_search_features(0)
        _native._set_search_features(self.features)

    def tearDown(self):
        _native._set_search_features(self.features)
        _native._set_nnue(True)

    def test_engine_embeds_the_published_blob(self):
        numbers = re.search(r"NNUE_DEFAULT_NETWORK\[\] = \{(.*?)\};", HEADER.read_text(), re.S).group(1)
        embedded = bytes(int(value) for value in numbers.replace("\n", " ").split(",") if value.strip())
        self.assertEqual(embedded, BLOB.read_bytes())

    def test_only_the_paired_agent_uses_the_network(self):
        users = [agent.id for agent in ALL_AGENTS if network_fingerprint(agent_weights(agent.id))]
        self.assertEqual(users, ["tournament-belgian-3"])
        _native._set_search_features(self.features & ~SEARCH_NNUE)
        self.assertIsNone(network_fingerprint(agent_weights("tournament-belgian-3")))

    def test_engine_matches_the_integer_reference(self):
        blob = BLOB.read_bytes()
        for board, player in random_boards(30):
            with self.subTest(cells=board.to_compact_token(), player=player):
                cells = _encode_board_cells(board)
                self.assertEqual(_native._nnue_evaluate(cells, board.score[BLACK], board.score[WHITE], player),
                                 reference(blob, board, player))

    def test_weighted_evaluation_adds_the_network_for_its_weights(self):
        weights = agent_weights("tournament-belgian-3")
        for board, player in random_boards(12):
            with self.subTest(cells=board.to_compact_token(), player=player):
                with_network = native.evaluate_weighted(board, player, weights)
                _native._set_search_features(self.features & ~SEARCH_NNUE)
                plain = native.evaluate_weighted(board, player, weights)
                _native._set_search_features(self.features)
                term = _native._nnue_evaluate(
                    _encode_board_cells(board), board.score[BLACK], board.score[WHITE], player)
                self.assertEqual(with_network, plain + term)

    def test_clearing_the_network_restores_the_weighted_search(self):
        board = Board()
        board.setup_layout("german_daisy")
        weights = agent_weights("tournament-belgian-3")
        search = lambda: native.search_weighted(
            board, BLACK, weights, depth=5, max_quiescence_depth=9, time_budget_ms=None,
            remaining_game_moves=None, tie_break="lexicographic", avoid_move=None, root_candidate_limit=0)
        _native._set_search_features(self.features & ~SEARCH_NNUE)
        plain = search()
        _native._set_search_features(self.features)
        _native._set_nnue(None)
        cleared = search()
        self.assertEqual((plain["move"], plain["score"], plain["nodes"]),
                         (cleared["move"], cleared["score"], cleared["nodes"]))


if __name__ == "__main__":
    unittest.main()
