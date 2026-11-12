"""
Simple BM25 document retriever for SciFact.

Each document is indexed as: title + abstract sentences.
Tokenization is deliberately naive (lowercase + alphanumeric tokens).
"""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

# Very simple tokenizer: lowercase, keep letter/number sequences
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase whitespace/token regex tokenizer."""
    return _TOKEN_RE.findall(text.lower())


def document_text(doc: dict[str, Any]) -> str:
    """Build the searchable text for one corpus document."""
    title = doc.get("title") or ""
    abstract = doc.get("abstract") or []
    # abstract is a list of sentences in SciFact
    if isinstance(abstract, list):
        abstract_str = " ".join(abstract)
    else:
        abstract_str = str(abstract)
    return f"{title} {abstract_str}".strip()


class BM25Retriever:
    """
    Thin wrapper around rank_bm25.BM25Okapi.

    Usage:
        retriever = BM25Retriever(corpus)
        results = retriever.retrieve(claim_text, top_k=10)
    """

    def __init__(self, corpus: list[dict[str, Any]]) -> None:
        self.corpus = corpus
        self.doc_ids = [doc["doc_id"] for doc in corpus]

        tokenized_corpus = [tokenize(document_text(doc)) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(
        self,
        claim: str,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """
        Rank corpus documents for a claim.

        Returns a list of (doc_id, score), highest score first.
        If top_k is None, return all documents.
        """
        query_tokens = tokenize(claim)
        scores = self.bm25.get_scores(query_tokens)

        ranked = sorted(
            zip(self.doc_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        if top_k is not None:
            return ranked[:top_k]
        return ranked

    def rank_of(self, claim: str, doc_id: int) -> int | None:
        """
        Return the 1-based rank of doc_id for this claim.
        None if the document is not in the corpus.
        """
        ranked = self.retrieve(claim, top_k=None)
        for i, (ranked_id, _score) in enumerate(ranked, start=1):
            if ranked_id == doc_id:
                return i
        return None
