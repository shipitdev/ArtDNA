import pytest
from styledna.transfer.engine import StyleTransferEngine
from styledna.models.authenticator import Authenticator
from styledna.text import extract_text_style_vector
from styledna.api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

def test_style_transfer_engine(sample_text):
    auth = Authenticator(use_deberta=False)
    engine = StyleTransferEngine(auth)

    source_style = extract_text_style_vector(sample_text)

    # Gap vector should be all zeros if target == source
    gap = engine.compute_style_gap(source_style, source_style)
    import numpy as np
    assert np.all(gap == 0)

    # Test verification loop
    result = engine.transfer_text_style(
        source_text=sample_text,
        source_style=source_style,
        target_style=source_style,
        target_author_id="target_a",
        author_vectors=[source_style]
    )

    assert "transferred_text" in result
    assert result["semantic_preservation_score"] > 0.0

def test_transfer_endpoint(sample_text):
    req_data = {
        "source_text": sample_text,
        "target_author_id": "target_a"
    }

    resp = client.post("/transfer/text", json=req_data)
    assert resp.status_code == 200
    assert "transferred_text" in resp.json()
