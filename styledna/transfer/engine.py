from typing import Dict, Any, Optional
import numpy as np
from styledna.core.types import StyleVector, MusicStyleVector
from styledna.models.authenticator import Authenticator
from sentence_transformers import SentenceTransformer

class StyleTransferEngine:
    """
    Phase 4: Style transfer API and Engine.
    """
    def __init__(self, authenticator: Authenticator):
        self.authenticator = authenticator
        # Content preservation model (semantic similarity)
        # Using a fast, small model for Phase 4
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        # Dummy LoRA store mapping author ID to "weights"
        self.lora_adapters = {}

    def _compute_text_vector_array(self, v: StyleVector) -> np.ndarray:
        flat = []
        if v.lexical.get("function_words"):
            flat.extend(list(v.lexical["function_words"].values()))
        if v.syntactic.get("pos_trigrams"):
            flat.extend(list(v.syntactic["pos_trigrams"].values()))
        flat = flat[:2048] + [0.0] * max(0, 2048 - len(flat))
        return np.array(flat)

    def compute_style_gap(self, source_style: StyleVector, target_style: StyleVector) -> np.ndarray:
        """
        Computes the delta vector: target_style - source_style.
        """
        src_arr = self._compute_text_vector_array(source_style)
        tgt_arr = self._compute_text_vector_array(target_style)
        return tgt_arr - src_arr

    def load_lora_adapter(self, author_id: str) -> bool:
        """
        Stub for loading a specific author's LoRA adapter.
        """
        if author_id not in self.lora_adapters:
            self.lora_adapters[author_id] = "loaded"
        return True

    def _generate_candidate(self, source_text: str, gap_vector: np.ndarray, author_id: str) -> str:
        """
        Stub for LLM generation. In production, prompts LLM with constraints derived
        from the gap vector and applies the LoRA adapter.
        """
        # For demonstration, we just slightly modify the text based on a heuristic
        # If gap suggests longer sentences, we join them. If shorter, we split.
        # But we just return a stubbed string for tests.
        return source_text + f" [Style: {author_id}]"

    def check_semantic_similarity(self, source_text: str, candidate_text: str) -> float:
        """
        Verifies that the generated text preserves the original meaning.
        """
        emb1 = self.semantic_model.encode([source_text])[0]
        emb2 = self.semantic_model.encode([candidate_text])[0]

        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(sim)

    def transfer_text_style(self, source_text: str, source_style: StyleVector, target_style: StyleVector, target_author_id: str, author_vectors: list[StyleVector]) -> Dict[str, Any]:
        """
        Verification Loop: Generate -> Authenticate -> Verify Semantics -> Iterate.
        """
        gap_vector = self.compute_style_gap(source_style, target_style)
        self.load_lora_adapter(target_author_id)

        best_candidate = ""
        best_auth_score = 0.0
        best_sem_score = 0.0

        max_iterations = 3
        threshold_auth = 0.85
        threshold_sem = 0.75

        for i in range(max_iterations):
            candidate = self._generate_candidate(source_text, gap_vector, target_author_id)

            # 1. Check semantics
            sem_score = self.check_semantic_similarity(source_text, candidate)

            # 2. Extract candidate style and run authenticator
            from styledna.text import extract_text_style_vector
            candidate_style = extract_text_style_vector(candidate)

            # Since DeBERTa is slow and this is just the framework, we use the authenticator.
            auth_score = self.authenticator.authenticate(candidate, candidate_style, author_vectors, [candidate])

            # Keep best
            if auth_score > best_auth_score and sem_score >= threshold_sem:
                best_auth_score = auth_score
                best_sem_score = sem_score
                best_candidate = candidate

            if auth_score >= threshold_auth and sem_score >= threshold_sem:
                break

        # Fallback if no candidate passes
        if not best_candidate:
            best_candidate = source_text
            best_sem_score = 1.0
            best_auth_score = 0.0

        return {
            "transferred_text": best_candidate,
            "authentication_score": best_auth_score,
            "semantic_preservation_score": best_sem_score,
            "success": best_auth_score >= threshold_auth and best_sem_score >= threshold_sem
        }

    def transfer_music_style(self, source_audio: bytes, target_style: MusicStyleVector) -> bytes:
        return source_audio
