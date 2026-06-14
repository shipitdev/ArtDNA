from typing import Dict, Any
import numpy as np
import librosa
from styledna.core.types import AudioInput

def extract_timbral_features(audio: AudioInput) -> Dict[str, Any]:
    """
    Layer 2: Timbral/Spectral Parameters
    """
    y, sr = audio.y, audio.sr

    # MFCCs (mean and std)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1).tolist()
    mfcc_std = np.std(mfcc, axis=1).tolist()

    # Spectral Centroid
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Spectral Flux (approximated by onset strength)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    spectral_flux = float(np.mean(onset_env))

    # Zero-Crossing Rate
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

    return {
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "spectral_centroid": spectral_centroid,
        "spectral_flux": spectral_flux,
        "zcr": zcr
    }
