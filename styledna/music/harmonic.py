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

    if symbolic is not None:
        # Stub advanced harmonic rhythm and modal bias
        features["harmonic_rhythm"] = 2.5 # stub
        features["modal_bias"] = 0.7 # stub

    return features
