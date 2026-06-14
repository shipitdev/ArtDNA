from collections import Counter
from typing import Dict, Any

def compute_character_ngrams(text: str, n: int = 3) -> Dict[str, float]:
    """
    Computes top character n-gram densities.
    """
    if len(text) < n:
        return {}

    ngrams = [text[i:i+n] for i in range(len(text) - n + 1)]
    counts = Counter(ngrams)

    total = len(ngrams)
    return {gram: count / total for gram, count in counts.items()}

def extract_character_features(text: str) -> Dict[str, Any]:
    """
    Layer 3: Character-Level Parameters
    """
    return {
        "char_bigrams": compute_character_ngrams(text, n=2),
        "char_trigrams": compute_character_ngrams(text, n=3)
    }
