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
    md("## 9–10. Holidays & intermittency\nAll UK bank holidays have zero sales (the operating calendar is learned from these closures, see `src/data/calendar.py`). Most modelled SKUs are *lumpy* (Syntetos–Boylan), counted below."),
    code("rep['operating_calendar_at_first_origin'], rep['point_in_time_adjustment']"),
    code("meta = pd.read_parquet(ROOT/'data/processed/sku_meta.parquet')\nmeta.demand_class.value_counts()"),
    code("display(Image(ROOT/'reports/figures/09_intermittency.png'))"),
]

res = [
    md("# 02 — Forecasting & inventory results (run `v2`)\nLoads the outputs of `scripts/evaluate.py` and `scripts/run_inventory.py`. Nothing here is typed in by hand. Headline numbers use the 3 **test** origins; the 2 validation origins were used for tuning only."),
    code(SETUP),
    code("R = ROOT/'experiments/results'\nsummary = json.loads((R/'summary.json').read_text())\n{k: summary[k] for k in ['tag', 'n_skus', 'test_origins', 'validation_origins', 'lowest_wrmsse', 'top_group', 'recommended']}"),
    md("## Main comparison (3 test origins) with 95% SKU-bootstrap CI"),
    code("t = pd.read_csv(R/'table_main_test.csv')\nt[['model','WRMSSE','WRMSSE_ci_low','WRMSSE_ci_high','WRMSSE_by_origin','RMSSE','WAPE','MAE','RMSE','MAPE','MAPE_coverage','bias','train_s','declared_worse']].round(3)"),
    code("display(Image(ROOT/'reports/figures/11_wrmsse_test.png'))"),
    md("## Model selection (rule fixed before the final run)"),
    code("sel = json.loads((R/'model_selection.json').read_text())\nprint(sel['rule'])\npd.DataFrame(sel['top_group_table']).round(3)"),
    md("## Statistical tests\nDiebold–Mariano (HAC + HLN correction, Holm-adjusted), Wilcoxon signed-rank and Friedman on per-SKU RMSSE."),
    code("pd.read_csv(R/'dm_tests_pairwise.csv').round(4)"),
    code("pd.read_csv(R/'wilcoxon_vs_arima.csv').round(4)"),
    code("json.loads((R/'statistical_tests.json').read_text())['friedman']"),
    md("## Horizon (main 28; cumulative 7 and 14 as additional analysis)"),
    code("pd.read_csv(R/'table_cumulative_horizon.csv').pivot(index='model', columns='horizon', values='WRMSSE').round(3)"),
    code("pd.read_csv(R/'table_by_horizon_bucket.csv').pivot(index='model', columns='bucket', values='RMSSE').round(3)"),
    code("display(Image(ROOT/'reports/figures/10_wape_by_horizon.png'))"),
    md("## Product characteristics"),
    code("pd.read_csv(R/'table_by_demand_class.csv').pivot(index='model', columns='demand_class', values='mean').round(3)"),
    code("pd.read_csv(R/'table_by_volume_tier.csv').pivot(index='model', columns='volume_tier', values='mean')[['low','medium','high']].round(3)"),
    md("## Residual analysis"),
    code("pd.read_csv(R/'residual_analysis.csv').round(3)"),
    code("display(Image(ROOT/'reports/figures/18_bias_by_weekday.png'))\ndisplay(Image(ROOT/'reports/figures/17_total_demand_forecasts.png'))"),
    md("## Ablation study"),
    code("pd.read_csv(R/'ablation_study.csv').round(4)"),
    code("display(Image(ROOT/'reports/figures/19_ablation.png'))"),
    md("## Accuracy vs cost & examples"),
    code("display(Image(ROOT/'reports/figures/12_accuracy_vs_cost.png'))\ndisplay(Image(ROOT/'reports/figures/14_example_forecasts.png'))"),
    md("## Inventory simulation (ASSUMED costs — relative comparison only)"),
    code("pd.read_csv(R/'inventory_summary.csv').round(3)"),
    md("Fill rate stays below the 95% target. Most lost units fall on days whose single-day demand exceeds the whole order-up-to level (wholesale spikes); the per-window fill rate rises as more out-of-sample error windows become available."),
    code("pd.read_csv(R/'inventory_summary.csv', index_col=0)[['fill_rate', 'lost_share_oversize_days', 'fill_rate_excl_oversize_days']].round(3)"),
    code("pd.read_csv(R/'inventory_fill_by_window.csv', index_col=0).round(3)"),
    code("pd.read_csv(R/'inventory_cost_at_matched_fill.csv').round(1)"),
    code("pd.read_csv(R/'inventory_sensitivity_lead_time.csv').pivot(index='policy', columns='lead_time_days', values='cost_vs_baseline_pct').round(1)"),
    code("s = json.loads((R/'inventory_summary.json').read_text())\n{k: s[k] for k in ['share_of_cost_scenarios_cheaper_than_baseline', 'accuracy_vs_inventory_spearman', 'error_history_windows']}"),
    code("pd.read_csv(R/'inventory_wilcoxon_vs_baseline.csv').round(4)"),
    code("display(Image(ROOT/'reports/figures/15_inventory_cost.png'))\ndisplay(Image(ROOT/'reports/figures/16_inventory_tradeoff.png'))"),
]

for name, cells in [("01_eda.ipynb", eda), ("02_results.ipynb", res)]:
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / name)
    print("executed", name)
