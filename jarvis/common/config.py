"""Global configuration and environment management for Jarvis."""

import os
from pathlib import Path
from pydantic import BaseModel, Field


# Centralized Model Registry
DEFAULT_BRAIN_MODEL = "qwen2.5:3b"
DEFAULT_RESEARCH_MODEL = "deepresearcher:latest"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:latest"


class TavilyConfig(BaseModel):
    api_keys: list[str] = Field(default_factory=list)
    cooldown_seconds: float = 600.0
    max_results_default: int = 5
    search_depth: str = "basic"
    include_answer: bool = False
    include_raw_content: bool = False
    include_images: bool = False


class OllamaConfig(BaseModel):
    host: str = "http://localhost:11434"
    model: str = DEFAULT_RESEARCH_MODEL
    temperature: float = 0.3
    max_retries: int = 2
    timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    connect_timeout_seconds: float = Field(default=5.0, gt=0, le=120)
    read_timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    total_timeout_seconds: float = Field(default=90.0, gt=0, le=600)


class JarvisConfig(BaseModel):
    app_name: str = "JARVIS Autonomous AI Assistant"
    version: str = "2.0.0"
    environment: str = "development"
    brain_model: str = DEFAULT_BRAIN_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    jev_model: str = "jev-latest"
    jev_endpoint: str = "https://api.typesafe.ai/v1/systemone"
    jev_timeout_seconds: float = Field(default=1.5, gt=0, le=10)
    jev_min_confidence: float = Field(default=0.72, ge=0, le=1)
    semantic_validation_enabled: bool = True
    qwen_timeout_seconds: float = Field(default=90.0, gt=0, le=600)

    research_model: str = DEFAULT_RESEARCH_MODEL
    tavily: TavilyConfig = Field(default_factory=TavilyConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)

    workspace_dir: Path = Field(default_factory=lambda: Path.cwd())
    log_level: str = "INFO"


_GLOBAL_CONFIG: JarvisConfig | None = None


def load_env_file(filepath: str | Path = ".env", override: bool = False) -> None:
    """Simple parser to load .env variables without external dependency."""
    p = Path(filepath)
    if not p.exists():
        return
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("'\"")
                if key and (override or key not in os.environ):
                    os.environ[key] = val
    except Exception:
        # Fail silently during config loading to avoid blocking startup
        # if env file is malformed or inaccessible
        pass


def get_config() -> JarvisConfig:
    """Load and return singleton configuration."""
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG is not None:
        return _GLOBAL_CONFIG

    # Load package .env first, then root .env so root .env takes precedence,
    # while explicit system environment variables take highest precedence.
    pkg_env = Path(__file__).resolve().parents[1] / ".env"
    if pkg_env.is_file():
        load_env_file(pkg_env, override=False)
    root_env = Path.cwd() / ".env"
    if root_env.is_file() and root_env != pkg_env:
        load_env_file(root_env, override=False)

    # Collect Tavily keys from environment
    tavily_keys = []
    main_key = os.environ.get("TAVILY_API_KEY")
    if main_key:
        tavily_keys.append(main_key)
    for i in range(1, 10):
        k = os.environ.get(f"TAVILY_API_KEY_{i}")
        if k and k not in tavily_keys:
            tavily_keys.append(k)

    tavily_cfg = TavilyConfig(
        api_keys=tavily_keys,
        cooldown_seconds=float(os.environ.get("TAVILY_COOLDOWN_SEC", "600")),
    )

    ollama_cfg = OllamaConfig(
        host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        model=os.environ.get("RESEARCH_MODEL", os.environ.get("OLLAMA_MODEL", DEFAULT_RESEARCH_MODEL)),
        timeout_seconds=float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "90")),
        connect_timeout_seconds=float(os.environ.get("OLLAMA_CONNECT_TIMEOUT_SECONDS", "5")),
        read_timeout_seconds=float(os.environ.get(
            "OLLAMA_READ_TIMEOUT_SECONDS", os.environ.get("OLLAMA_TIMEOUT_SECONDS", "90")
        )),
        total_timeout_seconds=float(os.environ.get(
            "OLLAMA_TOTAL_TIMEOUT_SECONDS", os.environ.get("OLLAMA_TIMEOUT_SECONDS", "90")
        )),
    )

    _GLOBAL_CONFIG = JarvisConfig(
        tavily=tavily_cfg,
        ollama=ollama_cfg,
        brain_model=os.environ.get("BRAIN_MODEL", DEFAULT_BRAIN_MODEL),
        embedding_model=os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        research_model=os.environ.get("RESEARCH_MODEL", os.environ.get("OLLAMA_MODEL", DEFAULT_RESEARCH_MODEL)),
        jev_model=os.environ.get("JEV_MODEL", "jev-latest"),
        jev_endpoint=os.environ.get("JEV_ENDPOINT", "https://api.typesafe.ai/v1/systemone"),
        jev_timeout_seconds=float(os.environ.get("JEV_TIMEOUT_SECONDS", "1.5")),
        jev_min_confidence=float(os.environ.get("JEV_MIN_CONFIDENCE", "0.72")),
        semantic_validation_enabled=os.environ.get("SEMANTIC_VALIDATION_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
        qwen_timeout_seconds=float(os.environ.get("QWEN_TIMEOUT_SECONDS", os.environ.get("JARVIS_QWEN_TIMEOUT", "90.0"))),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )
    return _GLOBAL_CONFIG
