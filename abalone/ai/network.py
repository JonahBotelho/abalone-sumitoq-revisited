"""The evaluation network compiled into the native engine.

The engine scores positions with the network only in searches whose weights equal the nine weights
stored with it, so a fingerprint from the engine identifies the evaluation an agent uses.
The source blob lives in abalone/ai/networks/ and scripts/embed_network.py compiles it in.
"""

from typing import Optional, Sequence

from ..native import require_available


def network_fingerprint(ordered_weights: Sequence[float]) -> Optional[str]:
    """Fingerprint of the network a search with these weights uses, or None for none."""
    native_ext = require_available()
    fingerprint = getattr(native_ext, "network_fingerprint", None)
    if fingerprint is None:
        return None
    return fingerprint(tuple(float(weight) for weight in ordered_weights))
