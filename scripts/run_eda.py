"""Exploratory data analysis: figures in reports/figures, numbers in reports/eda_stats.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

from src.data.calendar import UK_BANK_HOLIDAYS  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.plotting import SERIES, TEXT2, apply_style  # noqa: E402

apply_style()
cfg = load_config()
P = resolve_path(cfg["paths"]["processed_dir"])
FIG = resolve_path(cfg["paths"]["figures_dir"])
FIG.mkdir(parents=True, exist_ok=True)
stats: dict = {}

tx = pd.read_parquet(resolve_path(cfg["paths"]["interim_dir"]) / "transactions_clean.parquet")
pa = pd.read_parquet(P / "panel_all.parquet")
pn = pd.read_parquet(P / "panel.parquet")
meta = pd.read_parquet(P / "sku_meta.parquet")

# 1. Daily trend ---------------------------------------------------------------
daily = pa.groupby("Date")[["sales", "revenue"]].sum()
open_mask = daily["sales"] > 0
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(daily.index, daily["sales"], color=SERIES[0], lw=1, alpha=0.45, label="Daily units")
ax.plot(daily.index, daily["sales"].where(open_mask).rolling(28, min_periods=14).mean(), color=SERIES[0], label="28-day mean (open days)")
ax.set_title("Total daily units sold (all merchandise SKUs)")
ax.set_ylabel("Units")
ax.legend(loc="upper left")
fig.savefig(FIG / "01_daily_trend.png"); plt.close(fig)
m = daily.resample("MS").sum()
stats["monthly_units"] = {str(k.date()): float(v) for k, v in m["sales"].items()}
stats["monthly_revenue"] = {str(k.date()): float(v) for k, v in m["revenue"].items()}
stats["closed_days"] = int((~open_mask).sum())
stats["closed_non_saturday"] = [str(d.date()) for d in daily.index[(~open_mask) & (daily.index.dayofweek != 5)]]

# 2. Weekly & monthly patterns -----------------------------------------------
od = daily[open_mask]
dow = od.groupby(od.index.dayofweek)["sales"].mean()
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar([names[i] for i in dow.index], dow.values, color=SERIES[0], width=0.6)
axes[0].set_title("Mean units per open day by weekday"); axes[0].set_ylabel("Units")
axes[1].bar(m.index.strftime("%b %y"), m["sales"], color=SERIES[0], width=0.6)
axes[1].set_title("Units per month"); axes[1].tick_params(axis="x", rotation=60)
axes[1].text(0.01, 0.95, "Dec 2011 covers 1–8 Dec only", transform=axes[1].transAxes, color=TEXT2, fontsize=8, va="top")
fig.savefig(FIG / "02_weekly_monthly.png"); plt.close(fig)
stats["dow_mean_units"] = {names[i]: float(v) for i, v in dow.items()}
stats["dow_cv"] = float(dow.std() / dow.mean())

# 3. Seasonal decomposition (STL, weekly period) -------------------------------
stl = STL(daily["sales"], period=7, robust=True).fit()
fig, axes = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True)
for ax, (lbl, s) in zip(axes, [("Observed", stl.observed), ("Trend", stl.trend), ("Weekly seasonal", stl.seasonal), ("Residual", stl.resid)]):
    ax.plot(s.index, s.values, color=SERIES[0], lw=1.2); ax.set_ylabel(lbl)
axes[0].set_title("STL decomposition of total daily units (period = 7)")
fig.savefig(FIG / "03_stl_decomposition.png"); plt.close(fig)
var = lambda x: float(np.var(x))  # noqa: E731
stats["stl_strength"] = {
    "trend": max(0.0, 1 - var(stl.resid) / var(stl.trend + stl.resid)),
    "weekly_seasonal": max(0.0, 1 - var(stl.resid) / var(stl.seasonal + stl.resid)),
}

# 4. Distributions ------------------------------------------------------------
pos = pn.loc[pn["sales"] > 0, "sales"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(np.log10(tx["Quantity"]), bins=60, color=SERIES[0])
axes[0].set_title("Quantity per order line"); axes[0].set_xlabel("log10(units)")
axes[1].hist(np.log10(pos), bins=60, color=SERIES[0])
axes[1].set_title("Daily SKU demand when > 0 (modelling panel)"); axes[1].set_xlabel("log10(units)")
fig.savefig(FIG / "04_distributions.png"); plt.close(fig)
stats["line_quantity_quantiles"] = tx["Quantity"].quantile([.5, .9, .99, .999]).to_dict()
stats["panel_zero_share_all_days"] = float((pn["sales"] == 0).mean())
open_dates = daily.index[open_mask]
stats["panel_zero_share_open_days"] = float((pn.loc[pn["Date"].isin(open_dates), "sales"] == 0).mean())
stats["daily_sku_sales_quantiles_pos"] = pos.quantile([.5, .9, .99]).to_dict()
stats["daily_sku_sales_skew_pos"] = float(pos.skew())

# 5. Top products ---------------------------------------------------------------
desc = meta["description"]
by = tx.groupby("StockCode").agg(units=("Quantity", "sum"), revenue=("Revenue", "sum"))
lbl = lambda idx: [f"{c} {str(desc.get(c, tx.loc[tx.StockCode == c, 'Description'].iloc[0]))[:28]}" for c in idx]  # noqa: E731
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, col in zip(axes, ["units", "revenue"]):
    t = by[col].nlargest(12)[::-1]
    ax.barh(lbl(t.index), t.values, color=SERIES[0], height=0.6)
    ax.set_title(f"Top 12 SKUs by {col}"); ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "05_top_products.png"); plt.close(fig)
share = by["revenue"].sort_values(ascending=False).cumsum() / by["revenue"].sum()
stats["skus_for_80pct_revenue"] = int((share <= 0.8).sum() + 1)
stats["n_skus_with_sales"] = int(len(by))

# 6. Country performance (analogue of M5 "store") -------------------------------
cty = tx.groupby("Country").agg(revenue=("Revenue", "sum"), customers=("CustomerID", "nunique"), invoices=("InvoiceNo", "nunique"))
cty = cty.sort_values("revenue", ascending=False)
top = cty.head(10)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].barh(top.index, top["revenue"], color=SERIES[0], height=0.6); axes[0].set_title("Revenue by country (top 10)"); axes[0].set_xscale("log")
avg_basket = (tx.groupby(["Country", "InvoiceNo"])["Revenue"].sum().groupby("Country").mean()).reindex(top.index)
axes[1].barh(top.index, avg_basket, color=SERIES[0], height=0.6); axes[1].set_title("Mean invoice value (GBP)")
fig.tight_layout(); fig.savefig(FIG / "06_country.png"); plt.close(fig)
stats["uk_revenue_share"] = float(cty.loc["United Kingdom", "revenue"] / cty["revenue"].sum())
stats["mean_invoice_value_top10"] = avg_basket.round(1).to_dict()

# 7. Price vs demand ------------------------------------------------------------
pv = pn[pn["sales"] > 0].copy()
pv["lp"] = np.log(pv["price"]); pv["lq"] = np.log(pv["sales"])
el = []
for _sku, g in pv.groupby("StockCode", observed=True):
    if g["lp"].std() > 0.05 and len(g) >= 30:
        el.append(np.polyfit(g["lp"], g["lq"], 1)[0])
el = np.array(el)
skus_plot = meta.nlargest(3, "mean_daily_sales").index
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for i, s in enumerate(skus_plot):
    g = pv[pv["StockCode"] == s]
    axes[0].scatter(g["price"], g["sales"], s=10, alpha=0.6, color=SERIES[i], label=f"{s} {desc[s][:22]}")
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel("Average daily price (GBP)"); axes[0].set_ylabel("Units")
axes[0].set_title("Price vs daily units (3 highest-volume SKUs)"); axes[0].legend(fontsize=7)
axes[1].hist(np.clip(el, -10, 10), bins=50, color=SERIES[0]); axes[1].axvline(0, color=TEXT2, lw=1)
axes[1].set_title("Per-SKU log-log price slope"); axes[1].set_xlabel("slope (clipped to ±10)")
fig.savefig(FIG / "07_price_demand.png"); plt.close(fig)
stats["price_slope"] = {"n_skus": int(len(el)), "median": float(np.median(el)), "share_negative": float((el < 0).mean())}
# Price variation mainly reflects quantity-tier pricing (lower unit price for bulk lines).
stats["corr_line_price_qty_spearman"] = float(tx[["UnitPrice", "Quantity"]].corr(method="spearman").iloc[0, 1])

# 8. Demand heatmap (ISO week x weekday) ----------------------------------------
hm = daily.assign(week=daily.index.to_period("W-SUN").start_time, dow=daily.index.dayofweek).pivot_table(index="dow", columns="week", values="sales")
fig, ax = plt.subplots(figsize=(12, 3.2))
im = ax.imshow(hm.values, aspect="auto", cmap="Blues")
ax.set_yticks(range(7)); ax.set_yticklabels(names)
xt = range(0, hm.shape[1], 4); ax.set_xticks(list(xt)); ax.set_xticklabels([hm.columns[i].strftime("%d %b") for i in xt], rotation=45, fontsize=8)
ax.grid(False); ax.set_title("Total units by week and weekday"); fig.colorbar(im, ax=ax, label="Units")
fig.savefig(FIG / "08_demand_heatmap.png"); plt.close(fig)

# 9. Holidays -----------------------------------------------------------------
hol = [d for d in UK_BANK_HOLIDAYS if d in daily.index]
stats["bank_holidays_in_data"] = {str(d.date()): float(daily.loc[d, "sales"]) for d in hol}
after = [d + pd.DateOffset(days=1) for d in hol if d + pd.DateOffset(days=1) in od.index]
stats["mean_units_day_after_holiday"] = float(od.loc[after, "sales"].mean()) if after else None
stats["mean_units_open_day"] = float(od["sales"].mean())

# 10. Intermittency -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for i, c in enumerate(["erratic", "lumpy", "intermittent", "smooth"]):
    g = meta[meta["demand_class"] == c]
    if len(g):
        ax.scatter(g["adi"], g["cv2"], s=10, alpha=0.6, color=SERIES[i], label=f"{c} (n={len(g)})")
ax.axvline(1.32, color=TEXT2, lw=1, ls="--"); ax.axhline(0.49, color=TEXT2, lw=1, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ADI (days)"); ax.set_ylabel("CV²")
ax.set_title("Demand classification (Syntetos–Boylan)"); ax.legend(fontsize=8)
fig.savefig(FIG / "09_intermittency.png"); plt.close(fig)
stats["adi_quantiles"] = meta["adi"].quantile([.1, .5, .9]).to_dict()
stats["cv2_quantiles"] = meta["cv2"].quantile([.1, .5, .9]).to_dict()
stats["volume_tier_counts"] = meta["volume_tier"].value_counts().to_dict()

out = resolve_path("reports/eda_stats.json")
out.write_text(json.dumps(stats, indent=2, default=float))
print(json.dumps(stats, indent=2, default=float))
