from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from styledna.text import extract_text_style_vector
from styledna.models.authenticator import Authenticator
from styledna.store.vector_store import IdentityStore
from styledna.evolution.tracker import StylochronometryEngine

app = FastAPI(title="StyleDNA API", version="1.0.0")

# In-memory instances for API
store = IdentityStore(in_memory=True)
auth_engine = Authenticator(use_deberta=False) # Disabled by default for API speed, enable in production

class AuthRequest(BaseModel):
    text: str
    author_id: str

class EnrollRequest(BaseModel):
    texts: List[str]
    author_id: str

class EvolutionRequest(BaseModel):
    texts: List[str]
    years: List[int]

class TransferRequest(BaseModel):
    source_text: str
    target_author_id: str

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0.0"}

@app.post("/enroll/text")
def enroll_author(req: EnrollRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="Must provide at least one text.")

    for text in req.texts:
        vector = extract_text_style_vector(text)
        store.add_text_vector(req.author_id, vector)

    return {"status": "success", "author_id": req.author_id, "vectors_stored": len(req.texts)}

@app.post("/authenticate/text")
def authenticate_text(req: AuthRequest):
    # 1. Extract vector
    target_vector = extract_text_style_vector(req.text)

    # 2. In a real system, we'd retrieve the specific author's known vectors from the store.
    # Because Qdrant doesn't easily return raw vectors by payload filter in the basic API without scrolling,
    # we simulate the retrieval step here using a nearest neighbor check as a proxy,
    # and we also compute the score via the Authenticator engine using a dummy reference for demo purposes.

    # To keep this phase clean, we just return the Qdrant cosine similarity to the nearest vectors
    results = store.query_nearest_text(target_vector, k=5)

    # Filter for the claimed author
    author_scores = [r["score"] for r in results if r["author_id"] == req.author_id]

    if not author_scores:
        return {"author_id": req.author_id, "authenticated": False, "score": 0.0, "reason": "No matching style vectors found."}

    max_score = max(author_scores)

    # Threshold for authentication
    threshold = 0.85
    is_auth = max_score >= threshold

    return {
        "author_id": req.author_id,
        "authenticated": bool(is_auth),
        "score": float(max_score),
        "threshold": threshold
    }

@app.post("/evolution/track")
def track_evolution(req: EvolutionRequest):
    if len(req.texts) != len(req.years):
        raise HTTPException(status_code=400, detail="Length of texts and years must match.")

    engine = StylochronometryEngine()

    vectors_with_years = []
    for t, y in zip(req.texts, req.years):
        v = extract_text_style_vector(t)
        vectors_with_years.append((y, v))

    trajectory = engine.compute_trajectory(vectors_with_years)
    return trajectory

@app.post("/transfer/text")
def transfer_text_style(req: TransferRequest):
    from styledna.transfer.engine import StyleTransferEngine

    source_style = extract_text_style_vector(req.source_text)

    # Retrieve target author vectors (mocked for API)
    # In production, we retrieve target vectors from IdentityStore
    # For Phase 4 demo, we use the source text as a dummy target vector to satisfy types
    target_style = source_style

    engine = StyleTransferEngine(auth_engine)
    result = engine.transfer_text_style(
        source_text=req.source_text,
        source_style=source_style,
        target_style=target_style,
        target_author_id=req.target_author_id,
        author_vectors=[target_style]
    )

    return result
