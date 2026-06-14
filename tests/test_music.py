import pytest
import librosa
import music21
from styledna.music import extract_music_style_vector
from styledna.core.types import MusicStyleVector, AudioInput, SymbolicInput

def test_extract_music_style_vector_audio_only(synthetic_audio_path):
    y, sr = librosa.load(synthetic_audio_path, sr=None)
    audio_input = AudioInput(y=y, sr=sr)

    vector = extract_music_style_vector(audio=audio_input)

    assert isinstance(vector, MusicStyleVector)

    # Rhythmic
    assert "tempo" in vector.rhythmic
    assert "onset_variance" in vector.rhythmic

    # Timbral
    assert "mfcc_mean" in vector.timbral
    assert "spectral_centroid" in vector.timbral

    # Harmonic (audio only fallback)
    assert "chroma_mean" in vector.harmonic
    assert "chord_profile" in vector.harmonic
    assert "harmonic_rhythm" not in vector.harmonic # Stub requires symbolic

    # Structural
    assert "mean_section_length" in vector.structural

    # Melodic (should be empty without symbolic)
    assert vector.melodic == {}

def test_extract_music_style_vector_symbolic_only(synthetic_midi_path):
    s = music21.converter.parse(synthetic_midi_path)
    symbolic_input = SymbolicInput(stream=s)

    vector = extract_music_style_vector(symbolic=symbolic_input)

    assert isinstance(vector, MusicStyleVector)

    # Audio features should be empty
    assert vector.rhythmic == {}
    assert vector.timbral == {}
    assert vector.structural == {}

    # Harmonic
    assert "harmonic_rhythm" in vector.harmonic
    assert "modal_bias" in vector.harmonic
    assert "chroma_mean" not in vector.harmonic

    # Melodic
    # Flattened interval distribution keys are now interval_N
    # And melodic_contour_arch -> contour_arch
    assert any(k.startswith("interval_") for k in vector.melodic)
    assert "contour_arch" in vector.melodic

def test_extract_music_style_vector_both(synthetic_audio_path, synthetic_midi_path):
    y, sr = librosa.load(synthetic_audio_path, sr=None)
    audio_input = AudioInput(y=y, sr=sr)

    s = music21.converter.parse(synthetic_midi_path)
    symbolic_input = SymbolicInput(stream=s)

    vector = extract_music_style_vector(audio=audio_input, symbolic=symbolic_input)

    assert isinstance(vector, MusicStyleVector)
    assert vector.rhythmic != {}
    assert vector.timbral != {}
    assert vector.harmonic != {}
    assert vector.structural != {}
    assert vector.melodic != {}

    # Harmonic should have both audio and symbolic features
    assert "chroma_mean" in vector.harmonic
    assert "harmonic_rhythm" in vector.harmonic

def test_extract_music_style_vector_raises_on_empty():
    with pytest.raises(ValueError, match="Must provide either audio or symbolic input, or both."):
        extract_music_style_vector()
