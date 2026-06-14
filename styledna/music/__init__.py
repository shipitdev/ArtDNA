from typing import Optional
from styledna.core.types import MusicStyleVector, AudioInput, SymbolicInput
from .rhythmic import extract_rhythmic_features
from .timbral import extract_timbral_features
from .harmonic import extract_harmonic_features
from .melodic import extract_melodic_features
from .structural import extract_structural_features

def extract_music_style_vector(audio: Optional[AudioInput] = None, symbolic: Optional[SymbolicInput] = None) -> MusicStyleVector:
    """
    Main entry point for extracting the 5-layer music StyleVector.
    Gracefully handles missing audio or symbolic inputs.
    """
    if audio is None and symbolic is None:
        raise ValueError("Must provide either audio or symbolic input, or both.")

    return MusicStyleVector(
        rhythmic=extract_rhythmic_features(audio) if audio else {},
        timbral=extract_timbral_features(audio) if audio else {},
        harmonic=extract_harmonic_features(audio, symbolic),
        structural=extract_structural_features(audio) if audio else {},
        melodic=extract_melodic_features(symbolic)
    )

__all__ = [
    "extract_music_style_vector",
    "extract_rhythmic_features",
    "extract_timbral_features",
    "extract_harmonic_features",
    "extract_melodic_features",
    "extract_structural_features"
]
