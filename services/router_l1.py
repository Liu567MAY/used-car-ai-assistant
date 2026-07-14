"""L1 embedding KNN intent router for the v1.2 layered router."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

from langchain_chroma import Chroma

from config import rag_conf as config


logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[1]
_DEFAULT_SAMPLES_PATH = _ROOT_DIR / "data" / "l1_train_samples.json"
_CORE_INTENTS = frozenset({"recommend", "knowledge", "detail", "compare"})
_TOP_K = 5


class L1Result(NamedTuple):
    intent: str
    confidence: float
    slots: dict
    matched_query: str


class RouterL1Service:
    """Match short, semantically clear queries against a small intent index."""

    def __init__(
        self,
        embedding_model,
        index_collection: str,
        threshold: float = 0.65,
        *,
        chroma_store=None,
        samples_path: str | Path | None = None,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not isinstance(index_collection, str) or not index_collection.strip():
            raise ValueError("index_collection must be a non-empty string")

        self.embedding_model = embedding_model
        self.index_collection = index_collection.strip()
        self.threshold = float(threshold)
        self.samples_path = Path(samples_path) if samples_path else _DEFAULT_SAMPLES_PATH
        self._index_ready = False
        self._index_lock = Lock()

        if chroma_store is not None:
            self.vector_store = chroma_store
            self.collection = chroma_store._client.get_or_create_collection(
                name=self.index_collection,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self.vector_store = Chroma(
                collection_name=self.index_collection,
                embedding_function=self.embedding_model,
                collection_metadata={"hnsw:space": "cosine"},
                persist_directory=config.persist_directory,
            )
            self.collection = self.vector_store._collection

    def _load_samples(self) -> list[dict[str, Any]]:
        data = json.loads(self.samples_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("L1 training samples must be a list")

        samples: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("each L1 training sample must be an object")
            query = item.get("query")
            intent = item.get("intent")
            slots = item.get("slots", {})
            if not isinstance(query, str) or not query.strip():
                raise ValueError("L1 sample query must be a non-empty string")
            if intent not in _CORE_INTENTS:
                raise ValueError(f"unsupported L1 sample intent: {intent}")
            if not isinstance(slots, dict):
                raise ValueError("L1 sample slots must be an object")
            samples.append(
                {
                    "query": query.strip(),
                    "intent": intent,
                    "slots": dict(slots),
                    "source": str(item.get("source") or "unknown"),
                }
            )
        return samples

    def _ensure_index(self) -> None:
        if self._index_ready:
            return
        with self._index_lock:
            if self._index_ready:
                return
            if self.collection.count() == 0:
                samples = self._load_samples()
                texts = [sample["query"] for sample in samples]
                metadatas = [
                    {
                        "intent": sample["intent"],
                        "slots": json.dumps(sample["slots"], ensure_ascii=False),
                        "source": sample["source"],
                    }
                    for sample in samples
                ]
                ids = [
                    "l1-" + hashlib.sha256(
                        f"{sample['intent']}\0{sample['query']}".encode("utf-8")
                    ).hexdigest()
                    for sample in samples
                ]
                embeddings = self.embedding_model.embed_documents(texts)
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                )
                logger.info(
                    "L1 intent index initialized collection=%s samples=%d",
                    self.index_collection,
                    len(samples),
                )
            self._index_ready = True

    @staticmethod
    def _decode_slots(value: Any) -> dict:
        if value is None or value == "":
            return {}
        if isinstance(value, dict):
            return dict(value)
        if not isinstance(value, str):
            raise ValueError("L1 metadata slots must be JSON or an object")
        slots = json.loads(value)
        if not isinstance(slots, dict):
            raise ValueError("L1 metadata slots must decode to an object")
        return slots

    def route(self, query: str) -> L1Result | None:
        """Return a confident semantic match, or None so the pipeline uses L2."""
        normalized_query = (query or "").strip()
        if not normalized_query:
            return None

        try:
            self._ensure_index()
            count = int(self.collection.count())
            if count <= 0:
                return None

            query_embedding = self.embedding_model.embed_query(normalized_query)
            response = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(_TOP_K, count),
                include=["documents", "metadatas", "distances"],
            )

            documents = (response.get("documents") or [[]])[0]
            metadatas = (response.get("metadatas") or [[]])[0]
            distances = (response.get("distances") or [[]])[0]
            best_by_intent: dict[str, L1Result] = {}

            for document, metadata, distance in zip(documents, metadatas, distances):
                if not isinstance(metadata, dict):
                    continue
                intent = metadata.get("intent")
                if intent not in _CORE_INTENTS:
                    continue
                similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                candidate = L1Result(
                    intent=intent,
                    confidence=similarity,
                    slots=self._decode_slots(metadata.get("slots")),
                    matched_query=str(document or ""),
                )
                previous = best_by_intent.get(intent)
                if previous is None or candidate.confidence > previous.confidence:
                    best_by_intent[intent] = candidate

            if not best_by_intent:
                return None
            best = max(best_by_intent.values(), key=lambda item: item.confidence)
            if best.confidence + 1e-12 < self.threshold:
                return None

            logger.info(
                "L1 route hit query=%r intent=%s confidence=%.3f matched_query=%r",
                normalized_query,
                best.intent,
                best.confidence,
                best.matched_query,
            )
            return best
        except Exception as exc:
            logger.warning(
                "L1 route unavailable query=%r error=%s:%s",
                normalized_query,
                type(exc).__name__,
                exc,
            )
            return None
