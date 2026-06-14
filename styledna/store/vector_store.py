from typing import List, Optional, Dict, Any
from styledna.core.types import StyleVector, MusicStyleVector
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid
import numpy as np

class IdentityStore:
    """
    Phase 2: Qdrant vector store integration.
    Handles author embedding storage, upsert, and cosine similarity lookup.
    """
    def __init__(self, host: str = "localhost", port: int = 6333, in_memory: bool = True):
        if in_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(host=host, port=port)

        self.text_collection = "text_authors"
        self.music_collection = "music_authors"

        self._ensure_collections()

    def _ensure_collections(self):
        if not self.client.collection_exists(self.text_collection):
            self.client.create_collection(
                collection_name=self.text_collection,
                vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
            )

        if not self.client.collection_exists(self.music_collection):
            self.client.create_collection(
                collection_name=self.music_collection,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )

    def _vectorize_text(self, vector: StyleVector) -> List[float]:
        # Simplistic flattening/padding to 2048 dims for Phase 2
        flat = []
        if vector.lexical.get("function_words"):
            flat.extend(list(vector.lexical["function_words"].values()))
        if vector.syntactic.get("pos_trigrams"):
            flat.extend(list(vector.syntactic["pos_trigrams"].values()))

        # Pad or truncate to exactly 2048
        if len(flat) > 2048:
            flat = flat[:2048]
        else:
            flat.extend([0.0] * (2048 - len(flat)))

        return flat

    def _vectorize_music(self, vector: MusicStyleVector) -> List[float]:
        flat = []
        if vector.rhythmic.get("tempo"):
            flat.append(vector.rhythmic["tempo"])
        if vector.timbral.get("spectral_centroid"):
            flat.append(vector.timbral["spectral_centroid"])

        # We share the same identity embedding space.
        # But wait, Qdrant collections have fixed sizes (2048 for text, 512 for music).
        # We map music to its own collection but the API logic might unify them later.
        if len(flat) > 512:
            flat = flat[:512]
        else:
            flat.extend([0.0] * (512 - len(flat)))

        return flat

    def add_text_vector(self, author_id: str, vector: StyleVector, metadata: Optional[Dict[str, Any]] = None):
        vec_array = self._vectorize_text(vector)
        point_id = str(uuid.uuid4())

        payload = {"author_id": author_id}
        if metadata:
            payload.update(metadata)

        self.client.upsert(
            collection_name=self.text_collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vec_array,
                    payload=payload
                )
            ]
        )

    def query_nearest_text(self, vector: StyleVector, k: int = 5) -> List[Dict[str, Any]]:
        vec_array = self._vectorize_text(vector)

        search_result = self.client.query_points(
            collection_name=self.text_collection,
            query=vec_array,
            limit=k
        )

        # Adjust for query_points returning QueryResponse where points are in .points
        return [{"author_id": hit.payload["author_id"], "score": hit.score} for hit in search_result.points]

    def add_music_vector(self, author_id: str, vector: MusicStyleVector, metadata: Optional[Dict[str, Any]] = None):
        vec_array = self._vectorize_music(vector)
        point_id = str(uuid.uuid4())

        payload = {"author_id": author_id}
        if metadata:
            payload.update(metadata)

        self.client.upsert(
            collection_name=self.music_collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vec_array,
                    payload=payload
                )
            ]
        )

    def query_nearest_music(self, vector: MusicStyleVector, k: int = 5) -> List[Dict[str, Any]]:
        vec_array = self._vectorize_music(vector)

        search_result = self.client.query_points(
            collection_name=self.music_collection,
            query=vec_array,
            limit=k
        )

        return [{"author_id": hit.payload["author_id"], "score": hit.score} for hit in search_result.points]
