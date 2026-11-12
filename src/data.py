"""
Helpers for loading SciFact data.

Expects the dataset under data/scifact/ after running:
    python scripts/download_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

# Default location relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCIFACT_DIR = PROJECT_ROOT / "data" / "scifact"


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield records from a JSONL file one by one (useful for large files)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def scifact_path(*parts: str) -> Path:
    """Build a path inside data/scifact/."""
    return SCIFACT_DIR.joinpath(*parts)


def load_corpus(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the SciFact corpus (abstracts)."""
    base = Path(data_dir) if data_dir else SCIFACT_DIR
    return load_jsonl(base / "corpus.jsonl")


def load_claims(
    split: str = "train",
    data_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """
    Load claims for a given split.

    split: "train", "dev", or "test"
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"Unknown split: {split!r}. Use train, dev, or test.")

    base = Path(data_dir) if data_dir else SCIFACT_DIR
    return load_jsonl(base / f"claims_{split}.jsonl")
