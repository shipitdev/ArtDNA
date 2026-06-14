import pytest
import numpy as np
from styledna.evolution.tracker import StylochronometryEngine, AnomalyDetector, TimeWindow
from styledna.text import extract_text_style_vector
from copy import deepcopy

def test_stylochronometry_engine(sample_text):
    engine = StylochronometryEngine()

    v1 = extract_text_style_vector(sample_text)
    v2 = deepcopy(v1)
    v2.lexical["function_words"]["the"] = 0.9 # Mutate to create delta
    v3 = deepcopy(v2)
    v3.lexical["function_words"]["the"] = 0.1 # Mutate again

    vectors_with_years = [
        (2010, v1),
        (2011, v1),
        (2014, v2),
        (2017, v3)
    ]

    # Test segmentation
    windows = engine.segment_fixed_windows(vectors_with_years, window_size=3)
    assert len(windows) == 3 # 2010-2012, 2013-2015, 2016-2018

    # Test delta computation
    deltas = engine.compute_delta_vectors(windows)
    assert len(deltas) == 2

    # Test full trajectory
    result = engine.compute_trajectory(vectors_with_years)
    assert result["windows_count"] == 3
    assert result["deltas_count"] == 2
    assert result["archetype"] in ["stable", "diverging", "oscillating", "converging"]

def test_anomaly_detector():
    detector = AnomalyDetector()

    # Create normal deltas (needs enough normal points so std isn't skewed too high by the anomaly itself)
    deltas = [
        np.array([0.1, 0.1]),
        np.array([0.12, 0.1]),
        np.array([0.1, 0.11]),
        np.array([0.11, 0.1]),
        np.array([0.1, 0.1]),
        np.array([0.1, 0.12]),
        np.array([2.0, 2.0])  # This one is a massive anomaly
    ]

    anomalies = detector.check_anomaly(deltas)
    assert len(anomalies) == 1
    assert anomalies[0] == 6

from styledna.api.main import app
from fastapi.testclient import TestClient
client = TestClient(app)

def test_evolution_endpoint(sample_text):
    req_data = {
        "texts": [sample_text, sample_text, sample_text, sample_text],
        "years": [2010, 2011, 2014, 2017]
    }

    resp = client.post("/evolution/track", json=req_data)
    assert resp.status_code == 200

    data = resp.json()
    assert "archetype" in data
    assert data["windows_count"] == 3
