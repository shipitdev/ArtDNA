from typing import Dict, Any
import numpy as np
import librosa
from styledna.core.types import AudioInput

def extract_rhythmic_features(audio: AudioInput) -> Dict[str, Any]:
    """
    Layer 1: Temporal/Rhythmic Parameters
    """
    y, sr = audio.y, audio.sr

    # Tempo and beats
    tempo_array, beats = librosa.beat.beat_track(y=y, sr=sr)
    # Handle variations in librosa version (librosa 0.10+ returns float or 1D array)
    tempo = float(tempo_array[0]) if isinstance(tempo_array, np.ndarray) else float(tempo_array)

    # Onset strength
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_variance = float(np.var(onset_env))

    # Rhythmic density (events per second approx)
    duration = librosa.get_duration(y=y, sr=sr)
    rhythmic_density = len(beats) / max(duration, 0.1)

    return {
        "tempo": tempo,
        "onset_variance": onset_variance,
        "rhythmic_density": rhythmic_density
    }
