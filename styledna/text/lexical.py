from collections import Counter
import math
from typing import Dict, Any

def compute_ttr(tokens: list[str]) -> float:
    """
    Computes Type-Token Ratio (TTR) over a text.
    In Phase 1, we compute it globally. Production might use rolling 1000-word windows.
    """
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)

def compute_yule_k(tokens: list[str]) -> float:
    """
    Computes Yule's K vocabulary richness measure.
    """
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    m1 = sum(counts.values())
    m2 = sum(v ** 2 for v in counts.values())

    if m1 <= 1:
        return 0.0

    # Yule's K formula
    k = 10000 * ((m2 - m1) / (m1 * m1))
    return k

def compute_avg_word_length(tokens: list[str]) -> float:
    """
    Mean character count per token (considering only alphabetic tokens).
    """
    alpha_tokens = [t for t in tokens if t.isalpha()]
    if not alpha_tokens:
        return 0.0
    return sum(len(t) for t in alpha_tokens) / len(alpha_tokens)

def compute_function_words(tokens: list[str]) -> Dict[str, float]:
    """
    Computes normalized frequencies of top function words.
    Uses a small predefined list for Phase 1.
    """
    if not tokens:
        return {}

    function_words = {"the", "and", "of", "to", "a", "in", "that", "it", "is", "was", "for", "on", "are", "with", "as"}

    counts = Counter(t.lower() for t in tokens if t.lower() in function_words)
    total_tokens = len(tokens)

    return {fw: counts.get(fw, 0) / total_tokens for fw in function_words}

def compute_punctuation_profile(text: str) -> Dict[str, float]:
    """
    Computes frequency of punctuation per 1000 characters (or absolute counts).
    """
    if not text:
        return {}

    punct_marks = [',', ';', ':', '-', '(', ')', '!', '?']
    counts = Counter(text)

    # Normalize per 1000 characters
    norm_factor = 1000.0 / max(1, len(text))

    return {p: counts.get(p, 0) * norm_factor for p in punct_marks}

def extract_lexical_features(tokens: list[str], text: str) -> Dict[str, Any]:
    """
    Layer 1: Lexical Parameters
    """
    return {
        "ttr": compute_ttr(tokens),
        "yule_k": compute_yule_k(tokens),
        "avg_word_len": compute_avg_word_length(tokens),
        "function_words": compute_function_words(tokens),
        "punct_profile": compute_punctuation_profile(text)
    }
