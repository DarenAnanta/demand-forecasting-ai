"""Reproducible preprocessing: raw xlsx -> clean transactions -> daily SKU panel.

Outputs
-------
data/interim/transactions_clean.parquet
data/processed/panel_all.parquet           (all merchandise SKUs, long format)
data/processed/panel.parquet               (modelling SKU subset, long format)
data/processed/cancel_adjustments.parquet  (sales removed by later cancellations, with cancel date)
data/processed/sku_meta.parquet            (description, demand class, scale stats)
data/processed/data_report.json

Point-in-time rules (ISSUE-015, D-022): SKU selection and SKU metadata use only
the data *as known* at the earliest forecast origin (validation origins included).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.clean import clean_transactions  # noqa: E402
from src.data.load import load_raw_transactions  # noqa: E402
from src.data.panel import PanelData, asof_long, build_daily_panel, classify_demand, select_skus, sku_descriptions  # noqa: E402
from src.data.validate import validate_cancelled, validate_clean, validate_panel, validate_raw  # noqa: E402
from src.forecasting.origins import split_origins  # noqa: E402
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
    validate_raw(raw)
    clean, report, cancelled = clean_transactions(raw, dcfg["product_code_regex"], dcfg["end_date"])
    validate_clean(clean, dcfg["end_date"])
    validate_cancelled(cancelled)
    clean.to_parquet(interim / "transactions_clean.parquet", index=False)

    panel_all = build_daily_panel(clean, start=str(clean["Date"].min().date()), end=dcfg["end_date"])
    validate_panel(panel_all)
    panel_all.to_parquet(processed / "panel_all.parquet", index=False)
    cancelled_daily = (cancelled.groupby(["StockCode", "Date", "CancelDate"], observed=True)
                       .agg(units=("Quantity", "sum"), revenue=("Revenue", "sum")).reset_index())

    dates = pd.DatetimeIndex(np.sort(panel_all["Date"].unique()))
    split = split_origins(len(dates), ecfg)
    all_origins = split["validation"] + split["test"]
    cutoff = dates[all_origins[0]]
    sel = dcfg["panel_selection"]
    asof = asof_long(panel_all, cancelled_daily, cutoff)
    skus = select_skus(asof, cutoff, sel["min_age_days"], sel["min_active_days"], sel["max_days_since_last_sale"])

    panel = panel_all[panel_all["StockCode"].isin(skus)].copy()
    panel["StockCode"] = panel["StockCode"].astype(str).astype("category")
    validate_panel(panel)
    panel.to_parquet(processed / "panel.parquet", index=False)
    adj = cancelled_daily[cancelled_daily["StockCode"].astype(str).isin(set(skus))].copy()
    adj["StockCode"] = adj["StockCode"].astype(str)
    adj.to_parquet(processed / "cancel_adjustments.parquet", index=False)

    # Metadata from the point-in-time view at the earliest origin, open days only.
    total = asof.groupby("Date")["sales"].sum()
    open_days = total[total > 0].index
    hist = asof[asof["StockCode"].isin(skus) & asof["Date"].isin(open_days)]
    desc = sku_descriptions(clean[clean["Date"] <= cutoff])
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

    # Point-in-time diagnostics: how much history differs from the final view at each origin.
    pdata = PanelData.from_long(panel.assign(StockCode=panel["StockCode"].astype(str)), meta, adj)
    pit = {}
    for o in all_origins:
        h = pdata.truncate(o)
        added = float(h.Y.sum() - pdata.Y[:, : o + 1].sum())
        pit[str(dates[o].date())] = {"units_added_back": added, "share_of_history_units": added / float(h.Y.sum())}
    cal = pdata.truncate(all_origins[0]).operating_calendar()

    panel_hash = hashlib.sha256(pd.util.hash_pandas_object(panel[["StockCode", "Date", "sales"]], index=False).values.tobytes()).hexdigest()
    out = {
        "cleaning": report.to_dict(),
        "n_days": len(dates), "start": str(dates[0].date()), "end": str(dates[-1].date()),
        "origins": {"validation": {int(o): str(dates[o].date()) for o in split["validation"]},
                    "test": {int(o): str(dates[o].date()) for o in split["test"]}},
        "selection_cutoff": str(cutoff.date()),
        "n_skus_all": int(panel_all["StockCode"].nunique()), "n_skus_selected": len(skus),
        "selected_share_of_units": float(panel["sales"].sum() / panel_all["sales"].sum()),
        "selected_share_of_revenue": float(panel["revenue"].sum() / panel_all["revenue"].sum()),
        "demand_class_counts": meta["demand_class"].value_counts().to_dict(),
        "volume_tier_counts": meta["volume_tier"].value_counts().to_dict(),
        "cancelled_sale_lines": int(len(cancelled)),
        "point_in_time_adjustment": pit,
        "operating_calendar_at_first_origin": cal.describe(),
        "panel_sha256": panel_hash,
    }
    (processed / "data_report.json").write_text(json.dumps(out, indent=2))
    log.info("Data report: %s", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
