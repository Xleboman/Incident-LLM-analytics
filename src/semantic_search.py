from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from config import DATA_DIR
from src.ml_classifier import MLClassifierBackend

CACHE_DIR = DATA_DIR / "cache"
META_COLS = (
    "incident_id",
    "incident_text",
    "theme",
    "municipality",
    "settlement",
    "category",
    "severity",
    "is_problem",
)


def _indexable_frame(df: pl.DataFrame) -> pl.DataFrame:
    if "is_problem" in df.columns:
        return df.filter(pl.col("is_problem"))
    return df


@dataclass
class SemanticIndex:
    embeddings: np.ndarray
    meta: pd.DataFrame
    path: Path | None = None

    @classmethod
    def build(cls, df: pl.DataFrame, backend: MLClassifierBackend) -> SemanticIndex:
        work = _indexable_frame(df)
        texts = work.get_column("incident_text").cast(pl.Utf8).to_list()
        logger.info("Индексация {} текстов для семантического поиска…", len(texts))
        emb = backend.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        cols = [c for c in META_COLS if c in work.columns]
        meta = work.select(cols).to_pandas() if cols else pd.DataFrame()
        return cls(embeddings=np.asarray(emb, dtype=np.float32), meta=meta)

    def save(self, path: Path | None = None) -> Path:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out = path or CACHE_DIR / "semantic_index.npz"
        np.savez_compressed(
            out,
            embeddings=self.embeddings,
            meta_json=self.meta.to_json(orient="records", force_ascii=False),
        )
        self.path = out
        logger.info("Semantic index → {}", out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> SemanticIndex:
        data = np.load(path, allow_pickle=False)
        meta = pd.read_json(data["meta_json"].item())
        return cls(embeddings=data["embeddings"], meta=meta, path=Path(path))


def semantic_search(
    query: str,
    index: SemanticIndex,
    backend: MLClassifierBackend,
    *,
    top_n: int = 5,
) -> pd.DataFrame:
    q = (query or "").strip()
    if not q or index.embeddings.size == 0:
        return pd.DataFrame()

    q_emb = backend.encode([q])
    sims = cosine_similarity(q_emb, index.embeddings)[0]
    order = np.argsort(sims)[::-1][:top_n]

    out = index.meta.iloc[order].copy()
    out["similarity"] = sims[order].round(4)
    if "incident_text" in out.columns:
        out["incident_text"] = out["incident_text"].astype(str).str.slice(0, 400)
    return out.reset_index(drop=True)
