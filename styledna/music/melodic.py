from typing import Dict, Any, Optional
from styledna.core.types import SymbolicInput

def extract_melodic_features(symbolic: Optional[SymbolicInput]) -> Dict[str, Any]:
    """
    Layer 4: Melodic Parameters
    Relies almost entirely on symbolic input (MIDI/MusicXML).
    Stubbed for Phase 1.
    """
    if symbolic is None:
        return {}

    return {
        "interval_distribution": {"m2": 0.2, "M2": 0.3, "m3": 0.1, "M3": 0.15, "P4": 0.1, "P5": 0.15},
        "melodic_contour_arch": 0.4,
        "pitch_range": 24.0, # 2 octaves
        "melodic_density": 4.0 # Notes per beat
    }
