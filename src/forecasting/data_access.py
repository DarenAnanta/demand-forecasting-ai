"""Load the processed modelling panel as ``PanelData``."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.panel import PanelData
from src.utils.config import load_config, resolve_path


@lru_cache(maxsize=2)
def load_panel(processed_dir: str | None = None) -> PanelData:
    cfg = load_config()
    p = resolve_path(processed_dir or cfg["paths"]["processed_dir"])
    long = pd.read_parquet(p / "panel.parquet")
    meta = pd.read_parquet(p / "sku_meta.parquet")
    long["StockCode"] = long["StockCode"].astype(str)
    adj_path = p / "cancel_adjustments.parquet"
    adj = pd.read_parquet(adj_path) if adj_path.exists() else None
    return PanelData.from_long(long, meta, adj)


def level_groups(panel: PanelData) -> dict[str, np.ndarray]:
    """Hierarchy used for the adapted WRMSSE: total, demand class, SKU."""
    cls = panel.meta["demand_class"].to_numpy() if "demand_class" in panel.meta else np.zeros(panel.n_skus)
    return {"total": np.zeros(panel.n_skus, int), "demand_class": cls, "sku": np.arange(panel.n_skus)}
