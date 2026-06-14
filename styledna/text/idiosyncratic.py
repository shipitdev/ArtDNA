import re
from typing import Dict, Any, List
from spellchecker import SpellChecker
import spacy

def compute_misspelling_rate(tokens: List[str]) -> float:
    """
    Computes rate of misspelled words using pyspellchecker.
    """
    if not tokens:
        return 0.0

    spell = SpellChecker()
    # Filter alpha words only
    alpha_words = [word.lower() for word in tokens if word.isalpha()]
    if not alpha_words:
        return 0.0

    misspelled = spell.unknown(alpha_words)
    return len(misspelled) / len(alpha_words)

def compute_contraction_rate(text: str, doc: spacy.tokens.Doc) -> float:
    """
    Computes rate of contractions per sentence.
    We approximate by looking for apostrophes in word boundaries.
    """
    sents = list(doc.sents)
    if not sents:
        return 0.0

    contractions = re.findall(r"\b\w+'\w+\b", text)
    return len(contractions) / len(sents)

def compute_pronoun_ratios(doc: spacy.tokens.Doc) -> Dict[str, float]:
    """
    Computes first-person singular, plural, and second-person pronoun rates.
    """
    total_words = len([token for token in doc if token.is_alpha])
    if total_words == 0:
        return {"first_sg": 0.0, "first_pl": 0.0, "second": 0.0}

    first_sg = {"i", "me", "my", "mine", "myself"}
    first_pl = {"we", "us", "our", "ours", "ourselves"}
    second = {"you", "your", "yours", "yourself", "yourselves"}

    counts = {"first_sg": 0.0, "first_pl": 0.0, "second": 0.0}

    for token in doc:
        t = token.text.lower()
        if t in first_sg:
            counts["first_sg"] += 1
        elif t in first_pl:
            counts["first_pl"] += 1
        elif t in second:
            counts["second"] += 1

    return {k: v / total_words for k, v in counts.items()}

def extract_idiosyncratic_features(tokens: List[str], text: str, doc: spacy.tokens.Doc) -> Dict[str, Any]:
    """
    Layer 6: Idiosyncratic Parameters
    """
    return {
        "misspelling_rate": compute_misspelling_rate(tokens),
        "contraction_rate": compute_contraction_rate(text, doc),
        "pronoun_ratios": compute_pronoun_ratios(doc)
    }
