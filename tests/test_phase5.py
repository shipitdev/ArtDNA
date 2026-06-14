import pytest
from styledna.adversarial.attacks import Obfuscator
from styledna.models.authenticator import Authenticator
from styledna.text import extract_text_style_vector

def test_obfuscation_attacks(sample_text):
    auth = Authenticator(use_deberta=False)
    obf = Obfuscator()

    vector = extract_text_style_vector(sample_text)
    author_vectors = [vector]

    # Train SVM so it returns a real probability
    auth.train_svm([vector, vector], [vector, vector])

    results = obf.run_attack_suite(sample_text, author_vectors, auth)

    assert "baseline" in results
    assert "a4nt_score" in results
    assert "alison_score" in results
    assert results["a4nt_degradation"] >= 0
    assert results["alison_degradation"] >= 0
