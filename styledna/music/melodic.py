from typing import Dict, Any, Optional
from styledna.core.types import SymbolicInput

import music21
from collections import Counter
import numpy as np

def extract_melodic_features(symbolic: Optional[SymbolicInput]) -> Dict[str, Any]:
    """
    Layer 4: Melodic Parameters
    Relies almost entirely on symbolic input (MIDI/MusicXML).
    Phase 6: Replaced stubs with full music21 implementations.
    """
    if symbolic is None or symbolic.stream is None:
        return {}

    s = symbolic.stream

    # Extract all notes
    notes = list(s.flatten().notesAndRests)
    pitches = [n.pitch.midi for n in notes if n.isNote]

    # 1. Interval distribution
    intervals = []
    for i in range(len(pitches) - 1):
        intervals.append(abs(pitches[i+1] - pitches[i]))

    interval_counts = Counter(intervals)
    total_intervals = len(intervals) if intervals else 1
    interval_dist = {f"interval_{k}": v / total_intervals for k, v in interval_counts.items()}

    # 2. Pitch range
    pitch_range = max(pitches) - min(pitches) if pitches else 0.0

    # 3. Melodic contour (Huron's 5 types simplified heuristic)
    contour = "horizontal"
    if len(pitches) > 2:
        diffs = np.diff(pitches)
        if np.all(diffs > 0): contour = "rising"
        elif np.all(diffs < 0): contour = "falling"
        elif diffs[0] > 0 and diffs[-1] < 0: contour = "arch"
        elif diffs[0] < 0 and diffs[-1] > 0: contour = "inverted_arch"

    contour_onehot = {
        "contour_rising": 1.0 if contour == "rising" else 0.0,
        "contour_falling": 1.0 if contour == "falling" else 0.0,
        "contour_arch": 1.0 if contour == "arch" else 0.0,
        "contour_inverted_arch": 1.0 if contour == "inverted_arch" else 0.0,
        "contour_horizontal": 1.0 if contour == "horizontal" else 0.0,
    }

    # 4. Melodic density (notes per beat)
    duration_beats = s.highestTime
    density = len(pitches) / duration_beats if duration_beats > 0 else 0.0

    # 5. Scale fingerprint (Pitch classes)
    pcs = [p % 12 for p in pitches]
    pc_counts = Counter(pcs)
    scale_fingerprint = {f"pc_{i}": pc_counts.get(i, 0) / (len(pcs) or 1) for i in range(12)}

    features = {
        "pitch_range": float(pitch_range),
        "melodic_density": float(density)
    }
    features.update(interval_dist)
    features.update(contour_onehot)
    features.update(scale_fingerprint)

    return features
