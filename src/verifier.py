"""
Minimal NLI verifier for SciFact-style claim verification.

Uses a pretrained CrossEncoder:
    cross-encoder/nli-deberta-v3-small

Input:
    premise    = evidence text
    hypothesis = claim

Label order from the model:
    0 = contradiction
    1 = entailment
    2 = neutral

Mapped to SciFact-style labels:
    entailment     -> SUPPORT
    contradiction  -> CONTRADICT
    neutral        -> NEUTRAL
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

DEFAULT_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

# model output index -> our label
INDEX_TO_LABEL = {
    0: "CONTRADICT",
    1: "SUPPORT",
    2: "NEUTRAL",
}


class NLIVerifier:
    """Thin wrapper around a pretrained NLI CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        print(f"Loading NLI model: {model_name}")
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def predict_one(self, premise: str, hypothesis: str) -> str:
        """Predict SUPPORT / CONTRADICT / NEUTRAL for one pair."""
        scores = self.model.predict([(premise, hypothesis)])
        # predict returns a 1d array of 3 scores for a single pair
        label_idx = int(scores.argmax())
        return INDEX_TO_LABEL[label_idx]

    def predict_many(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
    ) -> list[str]:
        """
        Predict labels for many (premise, hypothesis) pairs.

        pairs: list of (premise, hypothesis)
        """
        if not pairs:
            return []

        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=True)
        # scores shape: (n, 3)
        labels = []
        for row in scores:
            label_idx = int(row.argmax())
            labels.append(INDEX_TO_LABEL[label_idx])
        return labels
