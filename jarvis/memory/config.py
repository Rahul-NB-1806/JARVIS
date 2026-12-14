"""Memory Module Configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class EmbedderConfig:
    provider: str = "ollama"
    model: str = "nomic-embed-text"
    host: str = "http://localhost:11434"
    batch_size: int = 16
    embedding_dim: int = 768
    timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("JARVIS_EMBED_TIMEOUT", os.getenv("EMBEDDER_TIMEOUT_SECONDS", "30.0")))
    )
    cooldown_seconds: float = field(
        default_factory=lambda: float(os.getenv("JARVIS_EMBED_COOLDOWN", "30.0"))
    )


@dataclass
class VectorStoreConfig:
    backend: str = "chroma"  # "chroma"
    collection_name: str = "jarvis_memory"
    distance_function: str = "cosine"  # "cosine" | "l2" | "ip"


@dataclass
class RetrievalConfig:
    k: int = 5
    candidate_pool: int = 20
    min_score: float = 0.35
    token_budget: int = 600
    budget_ms: int = 800
    weights: Dict[str, float] = field(default_factory=lambda: {
        "similarity": 0.65,
        "recency": 0.15,
        "importance": 0.10,
        "type": 0.10,
    })


@dataclass
class MemoryConfig:
    data_dir: Path = field(default_factory=lambda: Path(
        os.getenv("JARVIS_MEMORY_DIR", str(Path.home() / ".jarvis" / "memory"))
    ))
    db_filename: str = "memory.db"
    vector_dir_name: str = "chroma"
    backup_dir_name: str = "backups"
    log_dir_name: str = "logs"
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    enable_background_indexing: bool = True
    redact_secrets: bool = True

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / self.vector_dir_name

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / self.vector_dir_name

    @property
    def backup_dir(self) -> Path:
        return self.data_dir / self.backup_dir_name

    @property
    def log_dir(self) -> Path:
        return self.data_dir / self.log_dir_name

    @property
    def legacy_file_path(self) -> Path:
        return Path(".jarvis_memory.json")

    def ensure_directories(self) -> None:
        """Idempotently ensure the dedicated memory directory tree exists."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
