from typing import Dict, Any, List
from collections import Counter
import spacy

def compute_sentence_lengths(doc: spacy.tokens.Doc) -> Dict[str, float]:
    """
    Computes mean, max, min, and std of sentence lengths in words.
    """
    lengths = [len(list(s)) for s in doc.sents]
    if not lengths:
        return {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0}

    mean_len = sum(lengths) / len(lengths)
    var = sum((x - mean_len) ** 2 for x in lengths) / len(lengths)

    return {
        "mean": mean_len,
        "max": float(max(lengths)),
        "min": float(min(lengths)),
        "std": var ** 0.5
    }

def compute_pos_ngrams(doc: spacy.tokens.Doc, n: int = 3) -> Dict[str, float]:
    """
    Computes n-gram densities of POS tags.
    """
    pos_tags = [token.pos_ for token in doc]
    if len(pos_tags) < n:
        return {}

    ngrams = ["_".join(pos_tags[i:i+n]) for i in range(len(pos_tags) - n + 1)]
    counts = Counter(ngrams)

    total_ngrams = len(ngrams)
    return {gram: count / total_ngrams for gram, count in counts.items()}

def tree_depth(node: spacy.tokens.Token) -> int:
    """Recursively computes the depth of a dependency tree node."""
    if not list(node.children):
        return 1
    return 1 + max((tree_depth(child) for child in node.children), default=0)

def compute_dependency_depth(doc: spacy.tokens.Doc) -> float:
    """
    Computes mean depth of parse trees.
    """
    depths = []
    for sent in doc.sents:
        root = sent.root
        depths.append(tree_depth(root))

    if not depths:
        return 0.0
    return sum(depths) / len(depths)

def compute_passive_rate(doc: spacy.tokens.Doc) -> float:
    """
    Passive voice rate (approximate): look for auxpass dependencies.
    """
    sents = list(doc.sents)
    if not sents:
        return 0.0

    passive_count = sum(1 for token in doc if token.dep_ == "auxpass")
    return passive_count / len(sents)

def compute_sidorov_sngrams(doc: spacy.tokens.Doc) -> Dict[str, float]:
    """
    Stub for Sidorov syntactic n-grams.
    Source: Sidorov 2014, Syntactic n-grams.
    Complex custom tree algorithm, replaced with deterministic stub for now.
    """
    return {"stub_sngram_1": 0.5, "stub_sngram_2": 0.25}

# Phase 5 Adversarial Hardening: Syntactic patterns (like dependency depth and pos trigrams)
# survived A4NT rewriting attacks exceptionally well.
# Increasing weight for syntactic features in fusion.
WEIGHT_SYNTACTIC = 1.2

def extract_syntactic_features(doc: spacy.tokens.Doc) -> Dict[str, Any]:
    """
    Layer 2: Syntactic Parameters
    """
    return {
        "sent_length_stats": compute_sentence_lengths(doc),
        "pos_trigrams": compute_pos_ngrams(doc, n=3),
        "dependency_depth": compute_dependency_depth(doc),
        "passive_rate": compute_passive_rate(doc),
        "sidorov_sngrams": compute_sidorov_sngrams(doc)
    }
