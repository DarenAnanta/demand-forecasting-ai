"""Load raw transactions (xlsx) into a typed DataFrame, cached as Parquet."""
from __future__ import annotations

import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

log = get_logger(__name__)

RAW_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


def load_raw_transactions(use_cache: bool = True) -> pd.DataFrame:
    """Read ``Online Retail.xlsx`` and return the untouched transaction table.

    Identifiers are read as strings (``Description`` contains a few numeric
    cells in the source file). A Parquet copy is cached in ``data/interim``.
    """
    cfg = load_config()
    cache = resolve_path(cfg["paths"]["interim_dir"]) / "online_retail_raw.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    src = resolve_path(cfg["paths"]["raw_file"])
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `python scripts/download_data.py` first.")
    log.info("Reading %s (this takes ~10 s)", src)
    df = pd.read_excel(src, dtype={"InvoiceNo": str, "StockCode": str, "Description": str})
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw file is missing columns: {missing}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df
