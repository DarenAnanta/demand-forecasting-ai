"""Download the UCI Online Retail dataset (id 352) with checksum verification."""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

log = get_logger(__name__)


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(force: bool = False) -> Path:
    """Download and extract the dataset into ``data/raw/online_retail``.

    Returns the path to the extracted ``Online Retail.xlsx``. The raw file is
    never modified afterwards.
    """
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "online_retail.zip"
    xlsx_path = resolve_path(cfg["paths"]["raw_file"])

    if xlsx_path.exists() and not force:
        log.info("Raw file already present: %s", xlsx_path)
        return xlsx_path

    url = cfg["data"]["source_url"]
    log.info("Downloading %s", url)
    urllib.request.urlretrieve(url, zip_path)  # noqa: S310 (fixed https URL from config)

    digest = sha256(zip_path)
    expected = cfg["data"].get("source_sha256")
    if expected and digest != expected:
        raise ValueError(f"Checksum mismatch for {zip_path}: {digest} != {expected}")

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if names != ["Online Retail.xlsx"]:
            raise ValueError(f"Unexpected archive content: {names}")
        zf.extractall(raw_dir)
    log.info("Extracted %s", xlsx_path)
    return xlsx_path
