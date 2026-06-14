import numpy as np
from typing import Dict, List, Any
from styledna.core.types import StyleVector

# Phase 5 Adversarial Hardening: Burrows' Delta relies heavily on function words.
# A4NT and ALISON attacks demonstrate function words are highly manipulable.
# Therefore, we downgrade WEIGHT_DELTA from 1.0 to 0.6.
WEIGHT_DELTA = 0.6

def compute_burrows_cosine_delta(v1: StyleVector, v2: StyleVector) -> float:
    """
    Computes Burrows' Cosine Delta distance between two StyleVectors.
    Focuses purely on the normalized function words (Layer 1).
    A lower score means they are more similar.
    Returns 1.0 - cosine_similarity.
    """
    fw1 = v1.lexical.get("function_words", {})
    fw2 = v2.lexical.get("function_words", {})

    # Get union of all keys
    all_keys = list(set(fw1.keys()).union(set(fw2.keys())))
    if not all_keys:
        return 1.0 # Max distance if no function words found

    vec1 = np.array([fw1.get(k, 0.0) for k in all_keys])
    vec2 = np.array([fw2.get(k, 0.0) for k in all_keys])

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 1.0

    cosine_sim = np.dot(vec1, vec2) / (norm1 * norm2)

    # Delta is distance: 1 - sim
    return float(1.0 - cosine_sim)
