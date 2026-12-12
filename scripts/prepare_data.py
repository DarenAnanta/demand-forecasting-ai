"""Reproducible preprocessing: raw xlsx -> clean transactions -> daily SKU panel.

Outputs
-------
data/interim/transactions_clean.parquet
data/processed/panel_all.parquet   (all merchandise SKUs, long format)
data/processed/panel.parquet       (modelling SKU subset, long format)
data/processed/sku_meta.parquet    (description, demand class, scale stats)
data/processed/data_report.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.clean import clean_transactions  # noqa: E402
from src.data.load import load_raw_transactions  # noqa: E402
from src.data.panel import build_daily_panel, classify_demand, select_skus, sku_descriptions  # noqa: E402
from src.forecasting.origins import backtest_origins  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

log = get_logger("prepare_data")


def main() -> None:
    cfg = load_config()
    dcfg, ecfg = cfg["data"], cfg["experiment"]
    interim = resolve_path(cfg["paths"]["interim_dir"])
    processed = resolve_path(cfg["paths"]["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    raw = load_raw_transactions()
    clean, report = clean_transactions(raw, dcfg["product_code_regex"], dcfg["end_date"])
    clean.to_parquet(interim / "transactions_clean.parquet", index=False)

    panel_all = build_daily_panel(clean, start=str(clean["Date"].min().date()), end=dcfg["end_date"])
    panel_all.to_parquet(processed / "panel_all.parquet", index=False)

    dates = pd.DatetimeIndex(np.sort(panel_all["Date"].unique()))
    origins = backtest_origins(len(dates), ecfg["horizon"], ecfg["n_origins"], ecfg["origin_step"])
    first_cutoff = dates[origins[0]]
    sel = dcfg["panel_selection"]
    skus = select_skus(panel_all, first_cutoff, sel["first_sale_before"], sel["min_active_days"], sel["min_last_sale_after"])

    panel = panel_all[panel_all["StockCode"].isin(skus)].copy()
    panel["StockCode"] = panel["StockCode"].astype(str).astype("category")
    panel.to_parquet(processed / "panel.parquet", index=False)

    # Metadata computed on data up to the first origin only (no look-ahead).
    total = panel_all.groupby("Date")["sales"].sum()
    open_days = total[(total > 0) & (total.index <= first_cutoff)].index
    hist = panel[panel["Date"].isin(open_days)]
    desc = sku_descriptions(clean)
    rows = []
    for sku, g in hist.groupby("StockCode", observed=True):
        y = g["sales"].to_numpy()
        cls, adi, cv2 = classify_demand(y)
        rows.append({
            "StockCode": str(sku), "description": desc.get(sku, ""), "demand_class": cls,
            "adi": adi, "cv2": cv2, "mean_daily_sales": float(y.mean()),
            "zero_share": float((y == 0).mean()), "median_price": float(np.nanmedian(g["price"])),
        })
    meta = pd.DataFrame(rows).set_index("StockCode")
    q = meta["mean_daily_sales"].quantile([1 / 3, 2 / 3]).to_numpy()
    meta["volume_tier"] = np.select([meta["mean_daily_sales"] <= q[0], meta["mean_daily_sales"] <= q[1]], ["low", "medium"], "high")
    meta.to_parquet(processed / "sku_meta.parquet")

    out = {
        "cleaning": report.to_dict(),
        "n_days": len(dates), "start": str(dates[0].date()), "end": str(dates[-1].date()),
        "origins": {int(o): str(dates[o].date()) for o in origins},
        "n_skus_all": int(panel_all["StockCode"].nunique()), "n_skus_selected": len(skus),
        "selected_share_of_units": float(panel["sales"].sum() / panel_all["sales"].sum()),
        "selected_share_of_revenue": float(panel["revenue"].sum() / panel_all["revenue"].sum()),
        "demand_class_counts": meta["demand_class"].value_counts().to_dict(),
    }
    (processed / "data_report.json").write_text(json.dumps(out, indent=2))
    log.info("Data report: %s", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
