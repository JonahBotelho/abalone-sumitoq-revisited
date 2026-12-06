"""Static registry of selectable AI agents."""

from typing import Dict, List, Optional

from .defaults import DEFAULT_AGENT
from .heuristics import build_weighted_evaluator
from .presets import PRESET_AGENTS
from .types import AgentDefinition


ALL_AGENTS: List[AgentDefinition] = [DEFAULT_AGENT, *PRESET_AGENTS]

AGENTS_BY_ID: Dict[str, AgentDefinition] = {agent.id: agent for agent in ALL_AGENTS}
AGENTS_BY_ID["baseline-balanced"] = DEFAULT_AGENT

DEFAULT_BLACK_AI_ID = "default"
DEFAULT_WHITE_AI_ID = "default"

def list_agents() -> List[AgentDefinition]:
    """Return every selectable agent in stable registry order."""
    return list(ALL_AGENTS)


def list_agent_metadata() -> List[dict]:
    """Return serializable agent metadata for CLI/web selectors."""
    return [
        {
            "id": agent.id,
            "label": agent.label,
            "owner": agent.owner,
            "default_depth": agent.default_depth,
            "tie_break": agent.tie_break,
            "max_quiescence_depth": agent.max_quiescence_depth,
        }
        for agent in ALL_AGENTS
    ]


def get_agent(agent_id: str) -> AgentDefinition:
    """Resolve an agent ID or raise a helpful error."""
    try:
        return AGENTS_BY_ID[agent_id]
    except KeyError as exc:
        raise ValueError(f"Unknown AI agent '{agent_id}'.") from exc


def get_agent_weights(agent_id: str) -> Dict[str, float]:
    """Return the configured evaluator weights for a tunable agent."""
    agent = get_agent(agent_id)
    weights = getattr(agent.evaluator, "weights", None)
    if not weights:
        raise ValueError(f"AI agent '{agent_id}' does not expose tunable heuristic weights.")
    return {key: float(value) for key, value in weights.items()}


def build_runtime_agent(agent_id: str, weights: Dict[str, float]) -> AgentDefinition:
    """Build a runtime-only agent definition using overridden heuristic weights."""
    agent = get_agent(agent_id)
    return AgentDefinition(
        id=agent.id,
        label=agent.label,
        owner=agent.owner,
        evaluator=build_weighted_evaluator(weights),
        default_depth=agent.default_depth,
        tie_break=agent.tie_break,
        max_quiescence_depth=agent.max_quiescence_depth,
    )


def resolve_agent_for_runtime(
    agent_id: str,
    weight_overrides: Optional[Dict[str, Dict[str, float]]] = None,
) -> AgentDefinition:
    """Resolve an agent, applying a runtime-only weight override when present."""
    if weight_overrides and agent_id in weight_overrides:
        return build_runtime_agent(agent_id, weight_overrides[agent_id])
    return get_agent(agent_id)
