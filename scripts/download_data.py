"""
Download the official SciFact dataset and extract it into data/scifact/.

Usage:
    python scripts/download_data.py

If the expected files are already present, the download is skipped.
"""

from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

# Project root = parent of scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SCIFACT_DIR = DATA_DIR / "scifact"
ARCHIVE_PATH = DATA_DIR / "data.tar.gz"

SCIFACT_URL = (
    "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
)

# Files we expect after a successful extract
EXPECTED_FILES = [
    "corpus.jsonl",
    "claims_train.jsonl",
    "claims_dev.jsonl",
    "claims_test.jsonl",
]


def already_downloaded() -> bool:
    """Return True if all expected SciFact files are already in place."""
    return all((SCIFACT_DIR / name).is_file() for name in EXPECTED_FILES)


def download_archive(url: str, dest: Path) -> None:
    """Download url to dest (shows a simple progress message)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SciFact from:\n  {url}")
    print(f"Saving to:\n  {dest}")

    # urllib is enough here; no need for extra deps yet
    urllib.request.urlretrieve(url, dest)
    print("Download finished.")


def extract_archive(archive: Path, dest: Path) -> None:
    """
    Extract data.tar.gz into dest.

    The archive usually contains a top-level 'data/' folder with the jsonl files.
    We unwrap that so files end up directly under data/scifact/.
    """
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting into {dest} ...")

    with tarfile.open(archive, "r:gz") as tar:
        # Safer extraction: only members under the archive's data/ folder
        members = tar.getmembers()
        for member in members:
            # Skip directories; we only care about files
            if not member.isfile():
                continue

            # Paths inside the archive look like: data/corpus.jsonl
            parts = Path(member.name).parts
            if not parts:
                continue

            # Drop the leading 'data' folder if present
            if parts[0] == "data":
                relative = Path(*parts[1:])
            else:
                relative = Path(*parts)

            if not relative.parts:
                continue

            out_path = dest / relative
            out_path.parent.mkdir(parents=True, exist_ok=True)

            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with extracted, out_path.open("wb") as out:
                out.write(extracted.read())

    print("Extraction done.")


def main() -> int:
    if already_downloaded():
        print(f"SciFact data already found in {SCIFACT_DIR}")
        print("Skipping download.")
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if not ARCHIVE_PATH.is_file():
            download_archive(SCIFACT_URL, ARCHIVE_PATH)
        else:
            print(f"Archive already present at {ARCHIVE_PATH}, skipping download.")

        extract_archive(ARCHIVE_PATH, SCIFACT_DIR)

        if not already_downloaded():
            print(
                "Warning: extraction finished but some expected files are missing.",
                file=sys.stderr,
            )
            for name in EXPECTED_FILES:
                status = "ok" if (SCIFACT_DIR / name).is_file() else "MISSING"
                print(f"  {name}: {status}", file=sys.stderr)
            return 1

        print(f"SciFact is ready at {SCIFACT_DIR}")
        return 0

    except Exception as exc:
        print(f"Error while downloading / extracting SciFact: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
