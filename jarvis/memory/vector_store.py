"""Vector Store Abstraction and ChromaDB Implementation for Jarvis Memory."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from jarvis.memory.config import VectorStoreConfig
from jarvis.memory.models import MemoryHit, VectorRecord

logger = logging.getLogger(__name__)


class BaseVectorStore(ABC):
    """Abstract base class for vector search indexes."""

    @abstractmethod
    def upsert(self, records: List[VectorRecord]) -> None:
        """Insert or update vector records."""
        pass

    @abstractmethod
    def query(
        self,
        query_vector: List[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[MemoryHit]:
        """Query nearest vector records matching filters."""
        pass

    @abstractmethod
    def delete(
        self,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delete records by ID or metadata filter."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all records from the collection."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return total record count."""
        pass

    def is_healthy(self) -> bool:
        """Check if vector store is responsive."""
        try:
            self.count()
            return True
        except Exception:
            return False


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB implementation of the vector search index."""

    def __init__(
        self,
        persist_dir: Path | str,
        config: Optional[VectorStoreConfig] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.config = config or VectorStoreConfig()
        self.collection_name = self.config.collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.config.distance_function},
        )

    def upsert(self, records: List[VectorRecord]) -> None:
        if not records:
            return

        ids = [r.id for r in records]
        embeddings = [r.vector for r in records]
        documents = [r.text for r in records]
        metadatas = [r.metadata for r in records]

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as e:
            logger.error("Failed to upsert to ChromaDB: %s", e)
            raise

    def query(
        self,
        query_vector: List[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[MemoryHit]:
        if not query_vector or self.count() == 0:
            return []

        try:
            # Query chroma
            kwargs: Dict[str, Any] = {
                "query_embeddings": [query_vector],
                "n_results": min(top_k, max(1, self.count())),
            }
            if where:
                kwargs["where"] = where

            res = self._collection.query(**kwargs)
            hits: List[MemoryHit] = []

            ids = res.get("ids", [[]])[0]
            documents = res.get("documents", [[]])[0]
            metadatas = res.get("metadatas", [[]])[0]
            distances = res.get("distances", [[]])[0] if "distances" in res and res["distances"] else [0.0] * len(ids)

            for doc_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
                meta_dict = meta if isinstance(meta, dict) else {}
                mem_type = meta_dict.get("type", "episodic")
                agent = meta_dict.get("agent", "brain")
                ts = meta_dict.get("ts")
                
                # In cosine space, Chroma returns distance = 1 - cosine_sim
                # Therefore similarity = 1.0 - distance
                similarity = max(0.0, min(1.0, 1.0 - dist))

                hits.append(
                    MemoryHit(
                        id=doc_id,
                        text=doc_text,
                        type=mem_type,
                        similarity=similarity,
                        score=similarity,
                        agent=agent,
                        ts=ts,
                        metadata=meta_dict,
                    )
                )

            return hits
        except Exception as e:
            logger.warning("Vector query error: %s", e)
            return []

    def delete(
        self,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not ids and not where:
            return
        kwargs: Dict[str, Any] = {}
        if ids:
            unique_ids = list(dict.fromkeys(ids))
            if unique_ids:
                kwargs["ids"] = unique_ids
        if where:
            kwargs["where"] = where
        try:
            self._collection.delete(**kwargs)
        except Exception as e:
            logger.warning("Failed to delete from vector index: %s", e)
            raise

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception as e:
            logger.debug("delete_collection during reset encountered: %s", e)
        try:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.config.distance_function},
            )
        except Exception as e:
            logger.warning("Failed to reset/re-create vector collection: %s", e)

    def count(self) -> int:
        try:
            return self._collection.count()
        except Exception:
            return 0

    def close(self) -> None:
        """Release underlying client references to allow file unlocking on Windows."""
        self._collection = None
        self._client = None
