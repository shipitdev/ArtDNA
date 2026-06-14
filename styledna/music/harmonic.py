from typing import Dict, Any, Optional
import numpy as np
import librosa
from styledna.core.types import AudioInput, SymbolicInput

def extract_harmonic_features(audio: Optional[AudioInput], symbolic: Optional[SymbolicInput]) -> Dict[str, Any]:
    """
    Layer 3: Harmonic Parameters
    Extracts chroma from audio. Stubs complex chord profile from symbolic.
    """
    features = {}

    if audio is not None:
        y, sr = audio.y, audio.sr
        # Chroma features
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        features["chroma_mean"] = np.mean(chroma, axis=1).tolist()
        features["chroma_std"] = np.std(chroma, axis=1).tolist()

        # Simple chord profile estimation (histogram of max chroma bin)
        max_bins = np.argmax(chroma, axis=0)
        chord_hist, _ = np.histogram(max_bins, bins=12, range=(0, 12))
        chord_profile = (chord_hist / np.sum(chord_hist)).tolist() if np.sum(chord_hist) > 0 else [0]*12
        features["chord_profile"] = chord_profile

    if symbolic is not None and symbolic.stream is not None:
        import music21
        s = symbolic.stream

        # Chordify to get chords
        chordified = s.chordify()
        chords = list(chordified.flatten().getElementsByClass('Chord'))

        # 1. Harmonic Rhythm (chords per beat)
        duration_beats = s.highestTime
        features["harmonic_rhythm"] = len(chords) / duration_beats if duration_beats > 0 else 0.0

        # 2. Chord vocabulary histogram
        chord_types = [c.commonName for c in chords]
        import collections
        type_counts = collections.Counter(chord_types)
        total_chords = len(chords) or 1
        features["chord_vocab"] = {k: v/total_chords for k, v in type_counts.items()}

        # 3. Modal vs Tonal bias (heuristic based on key analysis)
        try:
            key = s.analyze('key')
            # Correlation coefficient of key profile matching (higher means more strongly tonal)
            features["modal_bias"] = 1.0 - key.correlationCoefficient
        except Exception:
            features["modal_bias"] = 0.5

        # 4. Dissonance profile
        dissonant_chords = sum(1 for c in chords if c.isConsonant() is False)
        features["dissonance_ratio"] = dissonant_chords / total_chords

    return features
