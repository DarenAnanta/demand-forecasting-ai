"""Generate and execute the analysis notebooks (outputs come from real execution)."""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = "import sys, json\nfrom pathlib import Path\nROOT = Path.cwd().parent\nsys.path.insert(0, str(ROOT))\nimport pandas as pd, numpy as np\nfrom IPython.display import Image, display, Markdown\npd.set_option('display.width', 160)"

eda = [
    md("# 01 — Exploratory Data Analysis (UCI Online Retail)\nFigures are produced by `scripts/run_eda.py`; this notebook loads the processed data, reproduces the key statistics and shows the figures with interpretation. Full write-up: `docs/EDA_FINDINGS.md`."),
    code(SETUP),
    md("## Data after cleaning"),
    code("rep = json.loads((ROOT/'data/processed/data_report.json').read_text())\npd.Series(rep['cleaning'])"),
    code("tx = pd.read_parquet(ROOT/'data/interim/transactions_clean.parquet')\ntx.head()"),
    code("tx.describe(include='all').T"),
    code("panel = pd.read_parquet(ROOT/'data/processed/panel.parquet')\nprint(panel.shape, panel.StockCode.nunique(), 'SKUs')\nprint('zero share:', (panel.sales==0).mean().round(3))\npanel.head()"),
    md("## Statistics used in the interpretation"),
    code("stats = json.loads((ROOT/'reports/eda_stats.json').read_text())\n{k: stats[k] for k in ['dow_mean_units','stl_strength','panel_zero_share_open_days','skus_for_80pct_revenue','uk_revenue_share','price_slope','corr_line_price_qty_spearman']}"),
    md("## 1. Trend\nStable volume Jan–Aug 2011, strong pre-Christmas ramp from September. Only one partial December is available, so yearly seasonality cannot be learned."),
    code("display(Image(ROOT/'reports/figures/01_daily_trend.png'))"),
    md("## 2. Weekly & monthly pattern\nThursday is the busiest day; the shop is closed on Saturdays."),
    code("display(Image(ROOT/'reports/figures/02_weekly_monthly.png'))"),
    md("## 3. STL decomposition"),
    code("display(Image(ROOT/'reports/figures/03_stl_decomposition.png'))"),
    md("## 4. Distributions — heavy right tail, many zeros"),
    code("display(Image(ROOT/'reports/figures/04_distributions.png'))"),
    md("## 5. Top products"),
    code("display(Image(ROOT/'reports/figures/05_top_products.png'))"),
    md("## 6. Countries (analogue of M5 stores)"),
    code("display(Image(ROOT/'reports/figures/06_country.png'))"),
    md("## 7. Price vs demand — dominated by quantity-tier pricing, not causal elasticity"),
    code("display(Image(ROOT/'reports/figures/07_price_demand.png'))"),
    md("## 8. Demand heatmap"),
    code("display(Image(ROOT/'reports/figures/08_demand_heatmap.png'))"),
    md("## 9–10. Holidays & intermittency\nAll UK bank holidays have zero sales. 934 of 1,075 SKUs are *lumpy* (Syntetos–Boylan)."),
    code("meta = pd.read_parquet(ROOT/'data/processed/sku_meta.parquet')\nmeta.demand_class.value_counts()"),
    code("display(Image(ROOT/'reports/figures/09_intermittency.png'))"),
]

res = [
    md("# 02 — Forecasting & inventory results\nLoads the outputs of `scripts/evaluate.py` and `scripts/run_inventory.py` (run `main`). Nothing here is typed in by hand."),
    code(SETUP),
    code("R = ROOT/'experiments/results'\ntest = pd.read_csv(R/'table_test_origin.csv')\ntest[['model','family','MAE','RMSE','MAPE','MAPE_coverage','sMAPE','WAPE','RMSSE','WRMSSE','train_time_s','infer_time_s']].sort_values('WRMSSE').round(3)"),
    md("## Mean over 3 rolling origins"),
    code("pd.read_csv(R/'table_mean_over_origins.csv').sort_values('WRMSSE_mean').round(3)"),
    code("pd.read_csv(R/'best_model_per_origin.csv')"),
    md("## RQ1 — statistical vs ML (paired Wilcoxon per SKU, Holm-adjusted)"),
    code("pd.read_csv(R/'wilcoxon_vs_arima_pooled.csv').round(4)"),
    code("json.loads((R/'statistical_tests.json').read_text())['friedman_test_origin']"),
    md("## RQ2 — product characteristics"),
    code("pd.read_csv(R/'table_by_demand_class.csv').pivot(index='model', columns='demand_class', values='mean').round(3)"),
    code("pd.read_csv(R/'table_by_volume_tier.csv').pivot(index='model', columns='volume_tier', values='mean')[['low','medium','high']].round(3)"),
    code("pd.read_csv(R/'share_best_per_sku_test.csv')"),
    md("## RQ3 — horizon"),
    code("pd.read_csv(R/'table_by_horizon_bucket.csv').pivot(index='model', columns='bucket', values='RMSSE').round(3)"),
    code("display(Image(ROOT/'reports/figures/10_wape_by_horizon.png'))"),
    md("## Accuracy vs cost & examples"),
    code("display(Image(ROOT/'reports/figures/12_accuracy_vs_cost.png'))\ndisplay(Image(ROOT/'reports/figures/14_example_forecasts.png'))"),
    md("## RQ4 — inventory simulation (assumed costs)"),
    code("pd.read_csv(R/'inventory_summary.csv').round(3)"),
    code("pd.read_csv(R/'inventory_wilcoxon_vs_baseline.csv').round(4)"),
    code("s = json.loads((R/'inventory_summary.json').read_text())\n{k: s[k] for k in ['spearman_wrmsse_vs_total_cost','spearman_wrmsse_vs_fill_rate','service_level','origins_simulated']}"),
    code("display(Image(ROOT/'reports/figures/15_inventory_cost.png'))\ndisplay(Image(ROOT/'reports/figures/16_inventory_tradeoff.png'))"),
]

for name, cells in [("01_eda.ipynb", eda), ("02_results.ipynb", res)]:
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / name)
    print("executed", name)
