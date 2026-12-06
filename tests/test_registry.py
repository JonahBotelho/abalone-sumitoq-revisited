import math
import unittest

from abalone.ai.defaults import DEFAULT_AGENT
from abalone.ai.heuristics import FEATURE_ORDER
from abalone.players.registry import get_agent, list_agents


class AgentRegistryTests(unittest.TestCase):
    def test_all_registered_agents_expose_complete_feature_weights(self):
        for agent in list_agents():
            for feature in FEATURE_ORDER:
                with self.subTest(agent=agent.id, feature=feature):
                    weights = agent.evaluator.weights
                    self.assertIn(feature, weights)
                    self.assertIsInstance(weights[feature], float)
                    self.assertTrue(math.isfinite(weights[feature]))

    def test_default_agent_and_legacy_alias_resolve(self):
        self.assertIn("default", [agent.id for agent in list_agents()])
        self.assertIs(get_agent("default"), DEFAULT_AGENT)
        self.assertIs(get_agent("baseline-balanced"), DEFAULT_AGENT)

    def test_belgian_daisy_variants_are_registered(self):
        agent_ids = [agent.id for agent in list_agents()]

        self.assertIn("tournament-belgian-1", agent_ids)
        self.assertIn("tournament-belgian-2", agent_ids)
        self.assertIn("tournament-belgian-3", agent_ids)
        self.assertNotIn("tournament-belgian", agent_ids)

    def test_belgian_daisy_variants_have_distinct_evaluators(self):
        self.assertIsNot(get_agent("tournament-belgian-1").evaluator, get_agent("tournament-belgian-2").evaluator)
        self.assertIsNot(get_agent("tournament-belgian-1").evaluator, get_agent("tournament-belgian-3").evaluator)
        self.assertIsNot(get_agent("tournament-belgian-2").evaluator, get_agent("tournament-belgian-3").evaluator)

    def test_german_daisy_variants_are_registered(self):
        agent_ids = [agent.id for agent in list_agents()]

        self.assertIn("tournament-german-1", agent_ids)
        self.assertIn("tournament-german-2", agent_ids)
        self.assertIn("tournament-german-3", agent_ids)
        self.assertNotIn("tournament-german", agent_ids)

    def test_german_daisy_variants_have_distinct_evaluators(self):
        self.assertIsNot(get_agent("tournament-german-1").evaluator, get_agent("tournament-german-2").evaluator)
        self.assertIsNot(get_agent("tournament-german-1").evaluator, get_agent("tournament-german-3").evaluator)
        self.assertIsNot(get_agent("tournament-german-2").evaluator, get_agent("tournament-german-3").evaluator)


if __name__ == "__main__":
    unittest.main()
