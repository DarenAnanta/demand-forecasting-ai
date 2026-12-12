"""API integration tests against synthetic artifacts in a temporary directory."""
import json

import pytest
import yaml
from fastapi.testclient import TestClient

from tests.conftest import make_panel


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import numpy as np
    import pandas as pd

    from src.utils.config import PROJECT_ROOT

    tmp = tmp_path_factory.mktemp("api")
    proc, art, res = tmp / "processed", tmp / "artifacts", tmp / "results"
    for d in (proc, art / "models", art / "results" / "t1", res):
        d.mkdir(parents=True)
    panel = make_panel(n_skus=6, n_days=200)
    long = pd.DataFrame({"StockCode": np.repeat(panel.sku_ids, panel.n_days), "Date": np.tile(panel.dates, panel.n_skus),
                         "sales": panel.Y.ravel(), "price": panel.P.ravel()})
    long["revenue"] = long.sales * long.price.fillna(0)
    long.to_parquet(proc / "panel.parquet"); long.to_parquet(proc / "panel_all.parquet")
    panel.meta.rename_axis("StockCode").to_parquet(proc / "sku_meta.parquet")
    (proc / "data_report.json").write_text(json.dumps({"start": "2011-01-03", "end": "2011-07-21", "n_days": 200, "n_skus_all": 6,
                                                       "n_skus_selected": 6, "selected_share_of_revenue": 1.0,
                                                       "cleaning": {"raw_rows": 10, "clean_rows": 8}, "origins": {"171": "x"}}))
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/default.yaml").read_text())
    cfg["paths"]["processed_dir"] = str(proc)
    cfg["paths"]["artifacts_dir"] = str(art)
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(cfg))

    mp = pytest.MonkeyPatch()
    mp.setenv("DFAI_CONFIG", str(tmp / "cfg.yaml"))
    mp.setenv("DFAI_ARTIFACTS_DIR", str(art))
    mp.setenv("DFAI_RESULTS_DIR", str(res))
    mp.setenv("DATABASE_URL", f"sqlite:///{tmp / 'test.db'}")

    from app.backend import store
    from src.forecasting.data_access import load_panel
    from src.models.tree_models import LightGBMForecaster
    from src.storage import db
    from src.utils.config import load_config

    load_config.cache_clear(); load_panel.cache_clear(); store.get_store.cache_clear(); db._engines.clear()
    H = 28
    test_origin = panel.n_days - 1 - H           # 171
    val = [test_origin - 2 * H, test_origin - H]  # 115, 143 -> error history for the inventory endpoint
    mdir = art / "models" / "t1"
    (mdir / "backtest").mkdir(parents=True); (mdir / "production").mkdir(parents=True)
    LightGBMForecaster(n_estimators=20, verbose=-1).fit(panel.truncate(test_origin)).save(mdir / "backtest" / "lightgbm.joblib")
    LightGBMForecaster(n_estimators=20, verbose=-1).fit(panel).save(mdir / "production" / "lightgbm.joblib")
    (mdir / "manifest.json").write_text(json.dumps({"git_commit": "test", "models": ["lightgbm"]}))
    (art / "LATEST_RUN").write_text("t1")
    rdir = art / "results" / "t1"
    (rdir / "config.json").write_text(json.dumps({"split": {"validation": val, "test": [test_origin]}}))
    rng = np.random.default_rng(0)
    runs = []
    for m in ("naive", "lightgbm"):
        frames = []
        for o in val + [test_origin]:
            y = panel.Y[:, o + 1: o + 1 + H]
            frames.append(pd.DataFrame({"model": m, "origin": o, "sku": np.repeat(panel.sku_ids, H), "h": np.tile(np.arange(1, H + 1), 6),
                                        "date": np.tile(panel.dates[o + 1: o + 1 + H], 6), "y": y.ravel(),
                                        "yhat": np.maximum(y.ravel() + rng.normal(0, 2, y.size), 0) if m == "lightgbm" else 1.0}))
            runs.append({"model": m, "origin": o, "origin_date": str(panel.dates[o].date()), "horizon": H, "n_skus": 6,
                         "train_time_s": 0.1, "infer_time_s": 0.01, "params": {}, "metrics": {"WRMSSE": 1.0}})
        pd.concat(frames).to_parquet(rdir / f"predictions_{m}.parquet")
    (rdir / "runs_naive_lightgbm.json").write_text(json.dumps(runs))

    from app.backend.main import app
    with TestClient(app) as c:
        yield c
    mp.undo()
    load_config.cache_clear(); load_panel.cache_clear(); store.get_store.cache_clear(); db._engines.clear()


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["n_skus"] == 6
    assert "lightgbm" in r["models_available"] and "xgboost" not in r["models_available"]
    assert "lightgbm" in r["models_available_future"]


def test_products_and_history(client):
    p = client.get("/api/v1/products").json()
    assert len(p) == 6
    assert len(client.get("/api/v1/products", params={"search": "item 3"}).json()) == 1
    h = client.get("/api/v1/products/SKU001").json()
    assert len(h["dates"]) == 200 and len(h["sales"]) == 200
    assert client.get("/api/v1/products/NOPE").status_code == 404


@pytest.mark.parametrize("model", ["naive", "seasonal_naive", "moving_average", "lightgbm"])
def test_forecast_backtest(client, model):
    r = client.post("/api/v1/forecast", json={"sku": "SKU002", "model": model, "horizon": 14, "mode": "backtest"})
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["forecast"]) == 14 and len(b["actual"]) == 14 and b["metrics"]["MAE"] >= 0 and b["request_id"]


def test_forecast_future(client):
    b = client.post("/api/v1/forecast", json={"sku": "SKU002", "model": "lightgbm", "horizon": 28, "mode": "future"}).json()
    assert b["actual"] is None and len(b["dates"]) == 28 and b["dates"][0] > b["history_dates"][-1]


def test_forecast_validation(client):
    assert client.post("/api/v1/forecast", json={"sku": "SKU002", "model": "naive", "horizon": 40}).status_code == 422
    assert client.post("/api/v1/forecast", json={"sku": "SKU002", "model": "prophet"}).status_code == 422
    assert client.post("/api/v1/forecast", json={"sku": "SKU002", "model": "xgboost"}).status_code == 503
    assert client.post("/api/v1/forecast", json={"sku": "NOPE", "model": "naive"}).status_code == 404


@pytest.mark.parametrize("ss_method", ["empirical", "normal"])
def test_inventory_optimize(client, ss_method):
    r = client.post("/api/v1/inventory/optimize", json={"sku": "SKU001", "model": "lightgbm", "mode": "backtest",
                                                        "service_level": 0.9, "lead_time_days": 2, "ss_method": ss_method})
    assert r.status_code == 200, r.text
    rec = r.json()["recommendation"]
    assert rec["ss_method"] == ss_method
    assert rec["n_past_windows"] == 2  # only windows ending at or before the backtest origin (no look-ahead)
    assert rec["error_source"].startswith("out-of-sample errors of lightgbm in 2")
    assert {"baseline", "forecast"} == set(rec["simulation"]) and rec["assumptions"]["lead_time_days"] == 2
    assert client.post("/api/v1/inventory/optimize", json={"sku": "SKU001", "service_level": 1.5}).status_code == 422
    # future mode uses all three stored windows
    f = client.post("/api/v1/inventory/optimize", json={"sku": "SKU001", "model": "lightgbm", "mode": "future"}).json()
    assert f["recommendation"]["n_past_windows"] == 3 and f["actual"] is None


def test_inventory_risk(client):
    b = client.get("/api/v1/inventory/risk", params={"model": "naive", "mode": "future"}).json()
    assert b["summary"]["n_skus"] == 6 and len(b["rows"]) == 6


def test_backtest_experiments_and_misc(client):
    assert len(client.get("/api/v1/backtest/SKU001").json()["rows"]) == 2 * 3 * 28
    runs = client.get("/api/v1/experiments").json()
    # synced from runs_*.json at startup, with the split derived from the run config
    assert len(runs) == 6 and {r["split"] for r in runs} == {"validation", "test"} and runs[0]["run_group"] == "t1"
    assert len(client.get("/api/v1/predictions/log").json()) >= 1
    assert client.get("/api/v1/evaluation").status_code == 200
    ov = client.get("/api/v1/overview").json()
    assert ov["n_skus_modelled"] == 6 and "Sat" in ov["operating_calendar"]["closed_weekdays"]
    assert client.get("/api/v1/experiments/manifest").json()["model_manifest"]["git_commit"] == "test"
    assert client.get("/api/v1/about").status_code == 200


def test_db_sync_is_idempotent(client):
    from app.backend.store import get_store
    from src.storage import db

    s = get_store()
    assert db.sync_runs_from_results(s.run_dir, "t1", [171]) == 0
    assert db.count_runs("t1") == 6


def test_cors_is_restricted(client):
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    r = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8501"
