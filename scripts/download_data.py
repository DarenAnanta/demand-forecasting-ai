"""Download the UCI Online Retail dataset into data/raw (idempotent)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.download import download_dataset  # noqa: E402

if __name__ == "__main__":
    print(download_dataset(force="--force" in sys.argv))
