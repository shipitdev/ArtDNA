import pytest
import numpy as np
import spacy
import music21
import soundfile as sf
import os
import tempfile

@pytest.fixture(scope="session")
def nlp():
    return spacy.load("en_core_web_lg")

@pytest.fixture(scope="session")
def sample_text():
    return (
        "The quick brown fox jumps over the lazy dog. "
        "It's a very sunny day, isn't it? We are enjoying the weather. "
        "Furthermore, I think the stylometric features are fascinating. "
        "They've been studied extensively."
    )

@pytest.fixture(scope="session")
def synthetic_audio_path():
    # Generate a 1-second sine wave at 440 Hz
    sr = 22050
    t = np.linspace(0, 1, sr, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t)

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    sf.write(path, y, sr)
    yield path
    os.remove(path)

@pytest.fixture(scope="session")
def synthetic_midi_path():
    # Create a simple MIDI stream using music21
    s = music21.stream.Score()
    p = music21.stream.Part()
    p.append(music21.note.Note('C4', type='quarter'))
    p.append(music21.note.Note('E4', type='quarter'))
    p.append(music21.note.Note('G4', type='half'))
    s.insert(0, p)

    fd, path = tempfile.mkstemp(suffix=".mid")
    os.close(fd)

    s.write('midi', fp=path)
    yield path
    os.remove(path)
