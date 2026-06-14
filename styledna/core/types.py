from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

@dataclass
class StyleVector:
    """
    Representation of an author's text style fingerprint.
    Dimensions map to the 6-layer architecture of the StyleDNA engine.
    """
    lexical: Dict[str, Any]
    syntactic: Dict[str, Any]
    character: Dict[str, Any]
    structural: Dict[str, Any]
    semantic: Dict[str, Any]
    idiosyncratic: Dict[str, Any]

    @property
    def total_dim(self) -> int:
        # In Phase 1, we don't enforce exact 2048 dims, but we can provide an estimate or placeholder
        return 2048

@dataclass
class MusicStyleVector:
    """
    Representation of a musician/composer's style fingerprint.
    Dimensions map to the 5-layer architecture of the StyleDNA engine.
    """
    rhythmic: Dict[str, Any]
    timbral: Dict[str, Any]
    harmonic: Dict[str, Any]
    structural: Dict[str, Any]
    melodic: Optional[Dict[str, Any]] = None # Mostly from symbolic input

    @property
    def total_dim(self) -> int:
        # In Phase 1, we don't enforce exact 512 dims, but we can provide an estimate or placeholder
        return 512

@dataclass
class AudioInput:
    """
    Represents an audio input for the music pipeline.
    """
    y: np.ndarray
    sr: int

@dataclass
class SymbolicInput:
    """
    Represents a symbolic music input (e.g., MIDI, MusicXML) for the music pipeline.
    """
    stream: Any # type: music21.stream.Score
