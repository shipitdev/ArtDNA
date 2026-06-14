import pytest
from styledna.store.vector_store import IdentityStore
from styledna.text import extract_text_style_vector
from styledna.models.authenticator import Authenticator
from styledna.api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

def test_qdrant_store(sample_text):
    store = IdentityStore(in_memory=True)
    vector = extract_text_style_vector(sample_text)

    store.add_text_vector("author_a", vector)

    results = store.query_nearest_text(vector, k=1)
    assert len(results) == 1
    assert results[0]["author_id"] == "author_a"
    assert results[0]["score"] > 0.9  # Should be very close to 1.0

def test_authenticator(sample_text):
    # Disable DeBERTa for speed in unit test
    auth = Authenticator(use_deberta=False)
    vector1 = extract_text_style_vector(sample_text)

    # Fake training data
    auth.train_svm([vector1], [vector1]) # SVM needs >=2 classes, it will skip if only 1, so let's mock it

    score = auth.authenticate(sample_text, vector1, [vector1], [sample_text])
    assert isinstance(score, float)
    assert 0 <= score <= 1.0

def test_api_endpoints(sample_text):
    # Enroll
    resp = client.post("/enroll/text", json={"texts": [sample_text, sample_text], "author_id": "test_auth"})
    assert resp.status_code == 200
    assert resp.json()["vectors_stored"] == 2

    # Authenticate
    resp2 = client.post("/authenticate/text", json={"text": sample_text, "author_id": "test_auth"})
    assert resp2.status_code == 200
    assert "authenticated" in resp2.json()
