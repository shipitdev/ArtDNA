from typing import Dict, Any

def compute_paragraph_lengths(text: str) -> Dict[str, float]:
    """
    Computes mean and std of paragraph lengths in sentences.
    We approximate sentences simply by splitting on periods for this structural analysis.
    """
    paragraphs = text.split('\n\n')
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    if not paragraphs:
        return {"mean": 0.0, "std": 0.0}

    # Count sentences per paragraph roughly
    lengths = [len([s for s in p.split('.') if s.strip()]) for p in paragraphs]

    mean_len = sum(lengths) / len(lengths)
    var = sum((x - mean_len) ** 2 for x in lengths) / len(lengths)

    return {
        "mean": mean_len,
        "std": var ** 0.5
    }

def extract_structural_features(text: str) -> Dict[str, Any]:
    """
    Layer 4: Structural Parameters
    """
    return {
        "para_length_stats": compute_paragraph_lengths(text)
    }
