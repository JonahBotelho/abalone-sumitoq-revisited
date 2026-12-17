"""Export the selectable agents and native heuristic weights for the web client."""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "abalone" / "static" / "agents.json"
sys.path.insert(0, str(REPO_ROOT))

from abalone.ai.heuristics import FEATURE_ORDER
from abalone.ai.network import network_fingerprint
from abalone.ai.registry import (
    ALL_AGENTS,
    DEFAULT_BLACK_AI_ID,
    DEFAULT_WHITE_AI_ID,
    get_agent_weights,
    list_agent_metadata,
)


def export_agents(output: Path = DEFAULT_OUTPUT) -> None:
    """Write agent metadata with weight arrays in native feature order."""
    if not ALL_AGENTS:
        raise ValueError("The agent registry must contain at least one selectable agent.")

    agent_ids = {agent.id for agent in ALL_AGENTS}
    fallback_id = ALL_AGENTS[0].id
    agents = list_agent_metadata()
    for agent in agents:
        weights = get_agent_weights(agent["id"])
        agent["weights"] = [weights[feature] for feature in FEATURE_ORDER]
        agent["network"] = network_fingerprint(agent["weights"])

    payload = {
        "feature_order": FEATURE_ORDER,
        "default_black_ai_id": DEFAULT_BLACK_AI_ID if DEFAULT_BLACK_AI_ID in agent_ids else fallback_id,
        "default_white_ai_id": DEFAULT_WHITE_AI_ID if DEFAULT_WHITE_AI_ID in agent_ids else fallback_id,
        "agents": agents,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to the output JSON file")
    args = parser.parse_args()
    export_agents(args.output)
    print(f"Exported agents to {args.output}")


if __name__ == "__main__":
    main()
