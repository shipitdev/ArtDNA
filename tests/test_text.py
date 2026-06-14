import pytest
from styledna.text import extract_text_style_vector
from styledna.core.types import StyleVector

def test_extract_text_style_vector_returns_correct_shape(sample_text):
    vector = extract_text_style_vector(sample_text)

    assert isinstance(vector, StyleVector)

    # Check Layer 1
    assert "ttr" in vector.lexical
    assert "yule_k" in vector.lexical
    assert "avg_word_len" in vector.lexical
    assert "function_words" in vector.lexical
    assert "punct_profile" in vector.lexical

    # Check Layer 2
    assert "sent_length_stats" in vector.syntactic
    assert "pos_trigrams" in vector.syntactic
    assert "dependency_depth" in vector.syntactic
    assert "passive_rate" in vector.syntactic
    assert "sidorov_sngrams" in vector.syntactic

    # Check Layer 3
    assert "char_bigrams" in vector.character
    assert "char_trigrams" in vector.character

    # Check Layer 4
    assert "para_length_stats" in vector.structural

    # Check Layer 5
    assert "sentiment_trajectory" in vector.semantic
    assert "liwc_scores" in vector.semantic
    assert "lda_topics" in vector.semantic

    # Check Layer 6
    assert "misspelling_rate" in vector.idiosyncratic
    assert "contraction_rate" in vector.idiosyncratic
    assert "pronoun_ratios" in vector.idiosyncratic

    # Basic value checks
    assert vector.lexical["ttr"] > 0
    assert len(vector.semantic["sentiment_trajectory"]) > 0
    assert vector.idiosyncratic["contraction_rate"] >= 0

def test_stub_types_and_shapes(sample_text):
    vector = extract_text_style_vector(sample_text)

    # Test LIWC stub
    liwc = vector.semantic["liwc_scores"]
    assert isinstance(liwc, dict)
    assert len(liwc) == 3
    for k, v in liwc.items():
        assert isinstance(k, str)
        assert isinstance(v, float)

    # Test LDA stub
    lda = vector.semantic["lda_topics"]
    assert isinstance(lda, dict)
    assert len(lda) == 2
    for k, v in lda.items():
        assert isinstance(k, str)
        assert isinstance(v, float)

    # Test Sidorov stub
    sngrams = vector.syntactic["sidorov_sngrams"]
    assert isinstance(sngrams, dict)
    assert len(sngrams) == 2
    for k, v in sngrams.items():
        assert isinstance(k, str)
        assert isinstance(v, float)

from styledna.text.distance import compute_burrows_cosine_delta

def test_burrows_cosine_delta(sample_text):
    vector1 = extract_text_style_vector(sample_text)

    # Identical vectors should have distance 0 (or very close)
    dist = compute_burrows_cosine_delta(vector1, vector1)
    assert dist < 1e-6

    # Create a vector with entirely different function word frequencies
    from styledna.core.types import StyleVector
    from copy import deepcopy
    vector2 = deepcopy(vector1)

    # Scramble the function words
    vector2.lexical["function_words"] = {"the": 0.0, "and": 0.0, "of": 0.0}

    dist_diff = compute_burrows_cosine_delta(vector1, vector2)
    assert dist_diff > 0.0
