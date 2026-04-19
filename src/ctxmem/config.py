"""Runtime settings, all overridable by environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ.get("CTXMEM_DATABASE_URL", "postgresql:///ctxmem")
    home: Path = Path(os.environ.get("CTXMEM_HOME", Path.home() / "ctxmem"))
    # A small model with no remote code: the research question is management, not embedding quality.
    embed_model: str = os.environ.get("CTXMEM_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = int(os.environ.get("CTXMEM_EMBED_DIM", "384"))
    embed_batch: int = int(os.environ.get("CTXMEM_EMBED_BATCH", "64"))
    embed_max_chars: int = int(os.environ.get("CTXMEM_EMBED_MAX_CHARS", "4000"))
    embed_max_tokens: int = int(os.environ.get("CTXMEM_EMBED_MAX_TOKENS", "256"))


settings = Settings()
