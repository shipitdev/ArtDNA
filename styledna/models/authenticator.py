import numpy as np
from typing import Dict, Any, List
from styledna.core.types import StyleVector
from styledna.text.distance import compute_burrows_cosine_delta
from styledna.models.providers import DeBERTaProvider
from sklearn.svm import SVC
import os

class Authenticator:
    """
    Phase 2: Authenticates an author using ensemble fusion:
    DeBERTa embedding cosine sim + Burrows' Delta + SVM char n-grams.
    """
    def __init__(self, use_deberta: bool = True):
        self.use_deberta = use_deberta
        # Only initialize the heavy model if requested
        self.deberta = DeBERTaProvider() if self.use_deberta else None

        # Learned weights for late fusion (stubbed weights for Phase 1/2)
        self.w_deberta = 0.4
        self.w_delta = 0.4
        self.w_svm = 0.2

        self.char_ngram_svm = SVC(probability=True)
        self._svm_trained = False

    def train_svm(self, author_vectors: List[StyleVector], other_vectors: List[StyleVector]):
        """
        Trains the local character n-gram SVM for a specific author.
        """
        X = []
        y = []

        for v in author_vectors:
            char_feats = self._extract_char_array(v)
            X.append(char_feats)
            y.append(1)

        for v in other_vectors:
            char_feats = self._extract_char_array(v)
            X.append(char_feats)
            y.append(0)

        if len(set(y)) > 1:
            self.char_ngram_svm.fit(X, y)
            self._svm_trained = True

    def _extract_char_array(self, v: StyleVector) -> np.ndarray:
        # Flatten char trigrams into a fixed array
        trigrams = v.character.get("char_trigrams", {})
        # Simplistic vectorization for demonstration
        # In prod, this uses a fixed vocabulary mapping
        return np.array([v for v in trigrams.values()][:100] + [0.0]*max(0, 100 - len(trigrams)))

    def authenticate(self, target_text: str, target_vector: StyleVector, author_vectors: List[StyleVector], author_texts: List[str] = None) -> float:
        """
        Returns a confidence score [0, 1] that the target_vector belongs to the author.
        """
        if not author_vectors:
            return 0.0

        # 1. Burrows Delta
        # Average distance to author's known vectors
        deltas = [compute_burrows_cosine_delta(target_vector, v) for v in author_vectors]
        avg_delta = sum(deltas) / len(deltas)
        # Convert distance to similarity [0, 1]
        sim_delta = max(0.0, 1.0 - avg_delta)

        # 2. SVM probability
        sim_svm = 0.5
        if self._svm_trained:
            target_char_array = self._extract_char_array(target_vector).reshape(1, -1)
            sim_svm = self.char_ngram_svm.predict_proba(target_char_array)[0][1]

        # 3. DeBERTa Similarity
        sim_deberta = 0.5
        if self.use_deberta and target_text and author_texts:
            target_emb = self.deberta.get_embedding(target_text)
            author_embs = [self.deberta.get_embedding(t) for t in author_texts[:3]] # limit for speed

            sims = []
            for emb in author_embs:
                cos_sim = np.dot(target_emb, emb) / (np.linalg.norm(target_emb) * np.linalg.norm(emb))
                sims.append(cos_sim)
            sim_deberta = sum(sims) / len(sims)

        # Ensemble fusion
        final_score = (self.w_deberta * sim_deberta) + (self.w_delta * sim_delta) + (self.w_svm * sim_svm)
        return float(final_score)
