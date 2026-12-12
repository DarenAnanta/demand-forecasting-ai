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

    from src.forecasting.data_access import load_panel
    from src.models.tree_models import LightGBMForecaster
    from src.storage import db
    from src.utils.config import load_config
    from app.backend import store

    load_config.cache_clear(); load_panel.cache_clear(); store.get_store.cache_clear(); db._engines.clear()
    test_origin = panel.n_days - 1 - 28
    LightGBMForecaster(n_estimators=20, verbose=-1).fit(panel.truncate(test_origin)).save(art / "models" / "lightgbm.joblib")
    (art / "LATEST_RUN").write_text("t1")
    pd.DataFrame({"model": "naive", "origin": test_origin, "sku": np.repeat(panel.sku_ids, 28), "h": np.tile(np.arange(1, 29), 6),
                  "date": np.tile(panel.dates[test_origin + 1:], 6), "y": panel.Y[:, test_origin + 1:].ravel(), "yhat": 1.0}
                 ).to_parquet(art / "results" / "t1" / "predictions_naive.parquet")
    pd.DataFrame({"model": "lightgbm", "sku": panel.sku_ids, "sigma": 2.0, "for_origin": test_origin}).to_parquet(art / "results" / "t1" / "sigma.parquet")
    db.add_experiment_run(run_group="t1", model="naive", origin=test_origin, origin_date="2011-06-23", horizon=28, n_skus=6,
                          params={}, metrics={"WRMSSE": 1.0}, train_time_s=0.0, infer_time_s=0.0)

    from app.backend.main import app
    with TestClient(app) as c:
        yield c
    mp.undo()
    load_config.cache_clear(); load_panel.cache_clear(); store.get_store.cache_clear(); db._engines.clear()


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["n_skus"] == 6 and "lightgbm" in r["models_available"] and "xgboost" not in r["models_available"]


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


def test_inventory_optimize(client):
    r = client.post("/api/v1/inventory/optimize", json={"sku": "SKU001", "model": "lightgbm", "mode": "backtest", "service_level": 0.9, "lead_time_days": 2})
    assert r.status_code == 200, r.text
    rec = r.json()["recommendation"]
    assert rec["sigma_forecast_daily"] == 2.0 and rec["sigma_source"].startswith("out-of-sample")
    assert {"baseline", "forecast"} == set(rec["simulation"]) and rec["assumptions"]["lead_time_days"] == 2
    assert client.post("/api/v1/inventory/optimize", json={"sku": "SKU001", "service_level": 1.5}).status_code == 422


def test_inventory_risk(client):
    b = client.get("/api/v1/inventory/risk", params={"model": "naive", "mode": "future"}).json()
    assert b["summary"]["n_skus"] == 6 and len(b["rows"]) == 6


def test_backtest_experiments_and_misc(client):
    assert len(client.get("/api/v1/backtest/SKU001").json()["rows"]) == 28
    runs = client.get("/api/v1/experiments").json()
    assert runs[0]["run_group"] == "t1"
    assert len(client.get("/api/v1/predictions/log").json()) >= 1
    assert client.get("/api/v1/evaluation").status_code == 200
    assert client.get("/api/v1/overview").json()["n_skus_modelled"] == 6
    assert client.get("/api/v1/about").status_code == 200
