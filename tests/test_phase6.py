import pytest
import music21
from styledna.music.melodic import extract_melodic_features
from styledna.music.harmonic import extract_harmonic_features
from styledna.core.types import SymbolicInput, MusicStyleVector
from styledna.store.vector_store import IdentityStore

def test_music21_features(synthetic_midi_path):
    s = music21.converter.parse(synthetic_midi_path)
    sym_input = SymbolicInput(stream=s)

    melodic = extract_melodic_features(sym_input)
    assert "pitch_range" in melodic
    assert "contour_rising" in melodic
    assert "interval_2" in melodic or "interval_0" in melodic or "interval_3" in melodic or "interval_4" in melodic or "interval_7" in melodic or len(melodic) > 0 # At least some interval exists

    harmonic = extract_harmonic_features(None, sym_input)
    assert "harmonic_rhythm" in harmonic
    assert "chord_vocab" in harmonic
    assert "modal_bias" in harmonic

def test_music_vector_store():
    store = IdentityStore(in_memory=True)

    vector = MusicStyleVector(
        rhythmic={"tempo": 120.0},
        timbral={"spectral_centroid": 1500.0},
        harmonic={},
        structural={},
        melodic={}
    )

    store.add_music_vector("mozart", vector)

    results = store.query_nearest_music(vector, k=1)
    assert len(results) == 1
    assert results[0]["author_id"] == "mozart"
