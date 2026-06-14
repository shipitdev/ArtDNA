import random
from typing import Dict, Any, List
from styledna.core.types import StyleVector
from styledna.models.authenticator import Authenticator
from styledna.text import extract_text_style_vector

class Obfuscator:
    """
    Phase 5: Adversarial Hardening (A4NT & ALISON styles).
    Attacks the authenticator by mutating text and vectors.
    """

    def a4nt_rewrite(self, text: str) -> str:
        """
        Simulates A4NT adversarial rewriting by altering highly manipulable features
        like punctuation, contractions, and sentence length.
        """
        # Simplistic heuristic substitution
        obfuscated = text.replace(";", ".")
        obfuscated = obfuscated.replace("it's", "it is")
        obfuscated = obfuscated.replace("won't", "will not")
        obfuscated = obfuscated.replace("I", "we")
        return obfuscated

    def alison_perturb(self, vector: StyleVector) -> StyleVector:
        """
        Simulates ALISON feature perturbation by adding noise directly to the style vector.
        """
        from copy import deepcopy
        v_copy = deepcopy(vector)

        # Perturb function words (highly manipulable)
        if "function_words" in v_copy.lexical:
            for k in v_copy.lexical["function_words"]:
                v_copy.lexical["function_words"][k] *= random.uniform(0.5, 1.5)

        # Syntactic n-grams are hard to manipulate, so we perturb them less
        if "pos_trigrams" in v_copy.syntactic:
            for k in v_copy.syntactic["pos_trigrams"]:
                v_copy.syntactic["pos_trigrams"][k] *= random.uniform(0.9, 1.1)

        return v_copy

    def run_attack_suite(self, text: str, author_vectors: List[StyleVector], authenticator: Authenticator) -> Dict[str, float]:
        """
        Runs both attacks and measures degradation in confidence scores.
        """
        original_vector = extract_text_style_vector(text)
        baseline_score = authenticator.authenticate(text, original_vector, author_vectors, [text])

        a4nt_text = self.a4nt_rewrite(text)
        a4nt_vector = extract_text_style_vector(a4nt_text)
        a4nt_score = authenticator.authenticate(a4nt_text, a4nt_vector, author_vectors, [text]) # using original text for mock DeBERTa reference

        alison_vector = self.alison_perturb(original_vector)
        alison_score = authenticator.authenticate(text, alison_vector, author_vectors, [text])

        return {
            "baseline": baseline_score,
            "a4nt_score": a4nt_score,
            "alison_score": alison_score,
            "a4nt_degradation": max(0.0, baseline_score - a4nt_score),
            "alison_degradation": max(0.0, baseline_score - alison_score)
        }
