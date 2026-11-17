"""
Simple dense retriever for SciFact using a pretrained SentenceTransformer.

Default model: sentence-transformers/all-MiniLM-L6-v2

Documents are encoded as title + abstract. Embeddings are L2-normalized so
cosine similarity is just a dot product. Corpus embeddings are cached under
outputs/cache/ so we don't re-encode every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.bm25 import document_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "outputs" / "cache"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever:
    """
    Encode the SciFact corpus once, then rank documents for a claim
    with cosine similarity.
    """

    def __init__(
        self,
        corpus: list[dict[str, Any]],
        model_name: str = DEFAULT_MODEL_NAME,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        batch_size: int = 64,
    ) -> None:
        self.corpus = corpus
        self.doc_ids = [doc["doc_id"] for doc in corpus]
        self.model_name = model_name
        self.batch_size = batch_size

        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.doc_embeddings = self._load_or_encode_corpus()

    def _cache_paths(self) -> tuple[Path, Path]:
        assert self.cache_dir is not None
        # short tag so different models don't collide
        tag = self.model_name.split("/")[-1]
        emb_path = self.cache_dir / f"{tag}_corpus_embeddings.npy"
        ids_path = self.cache_dir / f"{tag}_corpus_doc_ids.npy"
        return emb_path, ids_path

    def _load_or_encode_corpus(self) -> np.ndarray:
        """Load cached corpus embeddings if they match this corpus, else encode."""
        if self.cache_dir is not None:
            emb_path, ids_path = self._cache_paths()
            if emb_path.is_file() and ids_path.is_file():
                cached_ids = np.load(ids_path)
                if cached_ids.tolist() == self.doc_ids:
                    print(f"Loading cached corpus embeddings from {emb_path}")
                    return np.load(emb_path)
                print("Cache doc_ids do not match current corpus; re-encoding.")

        print(f"Encoding {len(self.corpus)} corpus documents...")
        texts = [document_text(doc) for doc in self.corpus]
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            emb_path, ids_path = self._cache_paths()
            np.save(emb_path, embeddings)
            np.save(ids_path, np.asarray(self.doc_ids))
            print(f"Saved corpus embeddings to {emb_path}")

        return embeddings

    def encode_claim(self, claim: str) -> np.ndarray:
        """Encode one claim (normalized). Shape: (dim,)"""
        emb = self.model.encode(
            [claim],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(emb[0], dtype=np.float32)

    def retrieve(
        self,
        claim: str,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """
        Rank all corpus documents for a claim by cosine similarity.

        Returns a list of (doc_id, score), highest score first.
        """
        query = self.encode_claim(claim)
        # normalized vectors => cosine sim = dot product
        scores = self.doc_embeddings @ query

        ranked = sorted(
            zip(self.doc_ids, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )

        if top_k is not None:
            return ranked[:top_k]
        return ranked
