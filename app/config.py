"""Runtime configuration, read once from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # --- provider credentials (server-side only) ---
    cohere_api_key: str = ""
    groq_api_key: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    pinecone_api_key: str = ""

    # --- vector DB: "pinecone" or "qdrant". Empty = qdrant only if QDRANT_URL is set (and no Pinecone key), else pinecone ---
    vector_db: str = ""
    pinecone_index: str = "mini-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- models / index ---
    collection: str = "mini_rag_chunks"
    embed_model: str = "embed-english-v3.0"
    embed_dim: int = 1024  # must match the embed model
    rerank_model: str = "rerank-v3.5"
    llm_model: str = "llama-3.3-70b-versatile"

    # --- chunking ---
    chunk_tokens: int = 1000  # target size (assignment: 800-1,200)
    chunk_overlap_pct: float = 0.12  # assignment: 10-15%

    # --- retrieval ---
    fetch_k: int = 20  # candidates pulled from the vector DB
    mmr_k: int = 8  # kept after MMR
    mmr_lambda: float = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity
    rerank_top_n: int = 4  # passages handed to the LLM
    relevance_threshold: float = 0.10  # below this rerank score => "no answer"

    # --- limits ---
    max_chars: int = 300_000
    max_upload_bytes: int = 2_000_000
    rate_limit_per_min: int = 30

    # --- rough price table for the cost estimate (USD) ---
    price_embed_per_m_tokens: float = 0.10
    price_rerank_per_1k_searches: float = 2.00
    price_llm_in_per_m_tokens: float = 0.59
    price_llm_out_per_m_tokens: float = 0.79

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            cohere_api_key=_str("COHERE_API_KEY"),
            groq_api_key=_str("GROQ_API_KEY"),
            qdrant_url=_str("QDRANT_URL"),
            qdrant_api_key=_str("QDRANT_API_KEY"),
            pinecone_api_key=_str("PINECONE_API_KEY"),
            vector_db=_str("VECTOR_DB").lower(),
            pinecone_index=_str("PINECONE_INDEX", d.pinecone_index),
            pinecone_cloud=_str("PINECONE_CLOUD", d.pinecone_cloud),
            pinecone_region=_str("PINECONE_REGION", d.pinecone_region),
            collection=_str("QDRANT_COLLECTION", d.collection),
            embed_model=_str("EMBED_MODEL", d.embed_model),
            embed_dim=_int("EMBED_DIM", d.embed_dim),
            rerank_model=_str("RERANK_MODEL", d.rerank_model),
            llm_model=_str("LLM_MODEL", d.llm_model),
            chunk_tokens=_int("CHUNK_TOKENS", d.chunk_tokens),
            chunk_overlap_pct=_float("CHUNK_OVERLAP_PCT", d.chunk_overlap_pct),
            fetch_k=_int("FETCH_K", d.fetch_k),
            mmr_k=_int("MMR_K", d.mmr_k),
            mmr_lambda=_float("MMR_LAMBDA", d.mmr_lambda),
            rerank_top_n=_int("RERANK_TOP_N", d.rerank_top_n),
            relevance_threshold=_float("RELEVANCE_THRESHOLD", d.relevance_threshold),
            max_chars=_int("MAX_CHARS", d.max_chars),
            max_upload_bytes=_int("MAX_UPLOAD_BYTES", d.max_upload_bytes),
            rate_limit_per_min=_int("RATE_LIMIT_PER_MIN", d.rate_limit_per_min),
            price_embed_per_m_tokens=_float("PRICE_EMBED_PER_M", d.price_embed_per_m_tokens),
            price_rerank_per_1k_searches=_float("PRICE_RERANK_PER_1K", d.price_rerank_per_1k_searches),
            price_llm_in_per_m_tokens=_float("PRICE_LLM_IN_PER_M", d.price_llm_in_per_m_tokens),
            price_llm_out_per_m_tokens=_float("PRICE_LLM_OUT_PER_M", d.price_llm_out_per_m_tokens),
        )

    @property
    def backend(self) -> str:
        if self.vector_db in ("pinecone", "qdrant"):
            return self.vector_db
        if self.pinecone_api_key:
            return "pinecone"
        return "qdrant" if self.qdrant_url else "pinecone"

    def missing_credentials(self) -> list[str]:
        required = {"COHERE_API_KEY": self.cohere_api_key, "GROQ_API_KEY": self.groq_api_key}
        if self.backend == "pinecone":
            required["PINECONE_API_KEY"] = self.pinecone_api_key
        else:
            required["QDRANT_URL"] = self.qdrant_url
            required["QDRANT_API_KEY"] = self.qdrant_api_key
        return [k for k, v in required.items() if not v]
