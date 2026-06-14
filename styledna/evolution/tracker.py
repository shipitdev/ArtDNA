import numpy as np
import hdbscan
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from styledna.core.types import StyleVector

@dataclass
class TimeWindow:
    start_year: int
    end_year: int
    vectors: List[StyleVector]

class StylochronometryEngine:
    """
    Phase 3: Career evolution engine using HDBSCAN on delta vectors.
    """

    def __init__(self):
        # We need at least min_cluster_size=2 for HDBSCAN, but with very small delta trajectories
        # (e.g. 2 deltas from 3 windows), we might need to adjust or fallback to heuristics.
        self.min_windows = 3

    def segment_fixed_windows(self, vectors_with_years: List[Tuple[int, StyleVector]], window_size: int = 3) -> List[TimeWindow]:
        """
        Segments vectors into fixed n-year windows.
        """
        if not vectors_with_years:
            return []

        vectors_with_years.sort(key=lambda x: x[0])
        min_year = vectors_with_years[0][0]
        max_year = vectors_with_years[-1][0]

        windows = []
        for start in range(min_year, max_year + 1, window_size):
            end = start + window_size - 1
            window_vectors = [v for y, v in vectors_with_years if start <= y <= end]
            if window_vectors:
                windows.append(TimeWindow(start_year=start, end_year=end, vectors=window_vectors))

        return windows

    def segment_event_based(self, vectors_with_years: List[Tuple[int, StyleVector]], event_year: int) -> List[TimeWindow]:
        """
        Segments into pre-event and post-event windows.
        """
        pre_event = [v for y, v in vectors_with_years if y < event_year]
        post_event = [v for y, v in vectors_with_years if y >= event_year]

        windows = []
        if pre_event:
            windows.append(TimeWindow(start_year=0, end_year=event_year-1, vectors=pre_event))
        if post_event:
            windows.append(TimeWindow(start_year=event_year, end_year=9999, vectors=post_event))

        return windows

    def _aggregate_window(self, window: TimeWindow) -> np.ndarray:
        """
        Averages features within a window to create a single representative vector array.
        """
        # Very simplified flattening for demonstration
        arrays = []
        for v in window.vectors:
            flat = []
            if v.lexical.get("function_words"):
                flat.extend(list(v.lexical["function_words"].values()))
            if v.syntactic.get("pos_trigrams"):
                flat.extend(list(v.syntactic["pos_trigrams"].values()))
            # Ensure fixed size for demo
            flat = flat[:2048] + [0.0] * max(0, 2048 - len(flat))
            arrays.append(flat)

        if not arrays:
            return np.zeros(2048)
        return np.mean(arrays, axis=0)

    def compute_delta_vectors(self, windows: List[TimeWindow]) -> List[np.ndarray]:
        """
        Computes delta = feature_vector(t+1) - feature_vector(t).
        """
        if len(windows) < 2:
            return []

        aggregated = [self._aggregate_window(w) for w in windows]
        deltas = []
        for i in range(len(aggregated) - 1):
            deltas.append(aggregated[i+1] - aggregated[i])

        return deltas

    def detect_archetype(self, deltas: List[np.ndarray]) -> str:
        """
        Uses HDBSCAN clustering on delta vectors to detect the evolution archetype.
        Because we might have very few deltas (e.g., a 10-year career = 3 windows = 2 deltas),
        HDBSCAN might struggle without synthetic augmentation. We implement the logic but
        provide heuristic fallbacks for small trajectories.
        """
        if len(deltas) < 2:
            return "insufficient_data"

        delta_matrix = np.vstack(deltas)

        # Calculate magnitudes and directions
        magnitudes = np.linalg.norm(delta_matrix, axis=1)
        mean_mag = np.mean(magnitudes)

        # In a real system with lots of authors, HDBSCAN clusters across the corpus of author trajectories.
        # Here we do a proxy using the sequence of deltas for a single author.
        if len(deltas) >= 5:
            try:
                clusterer = hdbscan.HDBSCAN(min_cluster_size=2)
                labels = clusterer.fit_predict(delta_matrix)
                # If everything is noise (-1) or same cluster, it's stable
                if len(set(labels)) <= 1:
                    return "stable"
                else:
                    return "oscillating"
            except Exception:
                pass

        # Heuristic fallbacks for short trajectories
        if mean_mag < 0.01:
            return "stable"

        # Check if consecutive deltas point in same or opposite directions
        cos_sims = []
        for i in range(len(deltas) - 1):
            n1 = np.linalg.norm(deltas[i])
            n2 = np.linalg.norm(deltas[i+1])
            if n1 > 0 and n2 > 0:
                sim = np.dot(deltas[i], deltas[i+1]) / (n1 * n2)
                cos_sims.append(sim)

        avg_sim = np.mean(cos_sims) if cos_sims else 0

        if avg_sim > 0.5:
            return "diverging"  # Moving consistently in one direction
        elif avg_sim < -0.5:
            return "oscillating" # Moving back and forth
        else:
            return "converging" # Simplifying or settling

    def compute_trajectory(self, vectors_with_years: List[Tuple[int, StyleVector]]) -> Dict[str, Any]:
        windows = self.segment_fixed_windows(vectors_with_years)
        if len(windows) < self.min_windows:
            return {"archetype": "insufficient_data", "deltas_count": len(windows)-1 if windows else 0}

        deltas = self.compute_delta_vectors(windows)
        archetype = self.detect_archetype(deltas)

        return {
            "archetype": archetype,
            "deltas_count": len(deltas),
            "windows_count": len(windows)
        }

class AnomalyDetector:
    """
    Phase 3: Detects ghostwriting, style breaks, or collaborations.
    Flags any window where delta exceeds 2 standard deviations.
    """
    def check_anomaly(self, deltas: List[np.ndarray]) -> List[int]:
        """
        Returns the indices of anomalous deltas.
        """
        if len(deltas) < 3:
            return []

        magnitudes = np.linalg.norm(np.vstack(deltas), axis=1)
        mean_mag = np.mean(magnitudes)
        std_mag = np.std(magnitudes)

        if std_mag == 0:
            return []

        threshold = mean_mag + (2 * std_mag)

        anomalies = []
        for i, mag in enumerate(magnitudes):
            if mag > threshold:
                anomalies.append(i)

        return anomalies
