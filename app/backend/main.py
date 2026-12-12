"""FastAPI application: forecasting, evaluation, inventory and experiment endpoints.

Run: ``uvicorn app.backend.main:app --reload`` (docs at /docs).
"""
from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.backend.schemas import (
    ForecastRequest,
    ForecastResponse,
    Health,
    InventoryRequest,
    InventoryResponse,
    Product,
    ProductHistory,
)
from app.backend.settings import settings
from app.backend.store import get_store
from src.evaluation.report import point_metrics
from src.inventory.policy import InventoryParams
from src.inventory.service import recommend
from src.models.registry import MAIN_MODELS, MODEL_INFO
from src.storage import db
from src.utils.config import load_inventory_config, resolve_path
from src.utils.logging import get_logger

log = get_logger("api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Mirror the run's experiment records into the database (idempotent), so that
    Experiment Tracking is populated for any backend (SQLite or PostgreSQL)."""
    s = get_store()
    if s.run_tag and s.run_dir.exists():
        try:
            n = db.sync_runs_from_results(s.run_dir, s.run_tag, s.run_config.get("split", {}).get("test"))
            log.info("experiment runs synced from %s: %d new", s.run_tag, n)
        except Exception:  # the API stays usable; the error is logged, not hidden
            log.exception("syncing experiment runs to the database failed")
    yield


app = FastAPI(title=settings.app_name, version="2.0.0", lifespan=lifespan,
              description="Demand forecasting (8 models, rolling-origin evaluated) and inventory optimisation on the UCI Online Retail dataset.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","), allow_methods=["*"], allow_headers=["*"])
api = APIRouter(prefix=settings.api_prefix)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code, 1000 * (time.perf_counter() - t0))
    return response


@app.exception_handler(KeyError)
async def key_error(_: Request, exc: KeyError):
    return JSONResponse(status_code=404, content={"detail": f"Not found: {exc.args[0] if exc.args else exc}"})


@app.exception_handler(FileNotFoundError)
async def missing_artifact(_: Request, exc: FileNotFoundError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _clean(v: Any) -> Any:
    """Make numpy/NaN values JSON-safe."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.to_dict(orient="records"))


@app.get("/health", response_model=Health, tags=["system"])
def health() -> Health:
    s = get_store()
    return Health(status="ok", run_tag=s.run_tag, n_skus=s.panel.n_skus, models_available=s.available_models("backtest"),
                  models_available_future=s.available_models("future"))


# ---- overview & data --------------------------------------------------------
@api.get("/overview", tags=["data"])
def overview() -> dict:
    s = get_store()
    dt = s.daily_totals
    rep = s.data_report
    summ = s.read_json("summary.json")
    inv = s.read_json("inventory_summary.json")
    meta = s.panel.meta
    return _clean({
        "dataset": "UCI Online Retail (id 352), UK online wholesaler/retailer",
        "date_range": [rep.get("start"), rep.get("end")], "n_days": rep.get("n_days"),
        "n_skus_all": rep.get("n_skus_all"), "n_skus_modelled": s.panel.n_skus,
        "selected_share_of_revenue": rep.get("selected_share_of_revenue"),
        "total_units": float(dt["sales"].sum()), "total_revenue": float(dt["revenue"].sum()),
        "daily": {"dates": dt["Date"].dt.strftime("%Y-%m-%d").tolist(), "units": dt["sales"].round(2).tolist(), "revenue": dt["revenue"].round(2).tolist()},
        "demand_class_counts": meta["demand_class"].value_counts().to_dict() if "demand_class" in meta else {},
        "volume_tier_counts": meta["volume_tier"].value_counts().to_dict() if "volume_tier" in meta else {},
        "test_origins": summ.get("test_origins"), "validation_origins": summ.get("validation_origins"),
        "lowest_wrmsse_model": summ.get("lowest_wrmsse"), "recommended_model": summ.get("recommended"),
        "top_group": summ.get("top_group"),
        "forecast_summary": summ.get("table_main", []), "inventory_pooled": inv.get("pooled", []),
        "cleaning": rep.get("cleaning", {}), "origins": rep.get("origins", {}), "operating_calendar": s.calendar,
    })


@api.get("/products", response_model=list[Product], tags=["data"])
def products(search: str | None = None, demand_class: str | None = None, volume_tier: str | None = None,
             sort_by: str = Query("mean_daily_sales", pattern="^(mean_daily_sales|zero_share|median_price|sku)$"),
             limit: int = Query(2000, ge=1, le=5000)) -> list[Product]:
    s = get_store()
    m = s.panel.meta.reset_index().rename(columns={"index": "sku", "StockCode": "sku"})
    if search:
        q = search.lower()
        m = m[m["sku"].str.lower().str.contains(q, regex=False) | m["description"].str.lower().str.contains(q, regex=False)]
    if demand_class:
        m = m[m["demand_class"] == demand_class]
    if volume_tier:
        m = m[m["volume_tier"] == volume_tier]
    m = m.sort_values(sort_by, ascending=sort_by == "sku").head(limit)
    return [Product(**{k: r[k] for k in Product.model_fields}) for r in m.to_dict(orient="records")]


@api.get("/products/{sku}", response_model=ProductHistory, tags=["data"])
def product_history(sku: str, start: str | None = None, end: str | None = None) -> ProductHistory:
    s = get_store()
    i = s.check_sku(sku)
    d = s.panel.dates
    mask = np.ones(len(d), bool)
    if start:
        mask &= d >= pd.Timestamp(start)
    if end:
        mask &= d <= pd.Timestamp(end)
    price = s.panel.P[i, mask]
    return ProductHistory(sku=sku, description=str(s.panel.meta.iloc[i]["description"]), dates=d[mask].strftime("%Y-%m-%d").tolist(),
                          sales=s.panel.Y[i, mask].tolist(), price=[None if np.isnan(p) else round(float(p), 4) for p in price])


# ---- forecasting ------------------------------------------------------------
@api.get("/models", tags=["forecasting"])
def models() -> list[dict]:
    s = get_store()
    test = s.read_csv("table_main_test.csv")
    avail, avail_f = set(s.available_models("backtest")), set(s.available_models("future"))
    tuned = s.cfg.get("_tuned_models", [])
    out = []
    for name in MAIN_MODELS:
        row = test[test.model == name].to_dict(orient="records") if len(test) else []
        out.append({"name": name, **MODEL_INFO[name], "available": name in avail, "available_future": name in avail_f,
                    "tuned": name in tuned, "params": _clean(s.cfg["models"].get(name, {})),
                    "test_metrics": _clean(row[0]) if row else None})
    return out


def _origin_and_dates(mode: str, horizon: int) -> tuple[str, pd.DatetimeIndex]:
    s = get_store()
    if mode == "backtest":
        o = s.test_origin
        return str(s.panel.dates[o].date()), s.panel.dates[o + 1: o + 1 + horizon]
    return str(s.panel.dates[-1].date()), s.panel.future_dates(horizon)


@api.post("/forecast", response_model=ForecastResponse, tags=["forecasting"])
def forecast(req: ForecastRequest) -> ForecastResponse:
    s = get_store()
    i = s.check_sku(req.sku)
    if req.model not in s.available_models(req.mode):
        raise HTTPException(503, f"Model '{req.model}' has no trained artifact for mode '{req.mode}'")
    try:
        fc = s.forecast(req.model, [req.sku], req.mode, req.horizon)[0]
    except Exception as exc:
        log.exception("forecast failed")
        raise HTTPException(500, f"Forecast failed: {exc}") from exc
    origin_date, dates = _origin_and_dates(req.mode, req.horizon)
    end = s.test_origin + 1 if req.mode == "backtest" else s.panel.n_days
    hist_d = s.panel.dates[max(0, end - 84): end]
    hist_y = s.panel.Y[i, max(0, end - 84): end]
    actual = metrics = None
    if req.mode == "backtest":
        actual = s.panel.Y[i, s.test_origin + 1: s.test_origin + 1 + req.horizon]
        metrics = point_metrics(actual, fc)
        actual = actual.tolist()
    rid = db.log_prediction("forecast", req.sku, req.model, req.model_dump(), {"total": float(fc.sum()), "metrics": metrics})
    return ForecastResponse(sku=req.sku, model=req.model, mode=req.mode, origin_date=origin_date, dates=dates.strftime("%Y-%m-%d").tolist(),
                            forecast=np.round(fc, 3).tolist(), actual=actual, history_dates=hist_d.strftime("%Y-%m-%d").tolist(),
                            history=hist_y.tolist(), metrics=_clean(metrics), request_id=rid)


@api.get("/backtest/{sku}", tags=["forecasting"])
def backtest_predictions(sku: str, origin: int | None = None) -> dict:
    """Stored rolling-origin predictions of every model for one SKU."""
    s = get_store()
    s.check_sku(sku)
    p = s.predictions
    p = p[p.sku == sku]
    if origin is not None:
        p = p[p.origin == origin]
    p = p.assign(date=pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d"))
    return {"sku": sku, "origins": sorted(map(int, p.origin.unique())), "rows": _records(p[["model", "origin", "h", "date", "y", "yhat"]])}


# ---- evaluation -------------------------------------------------------------
@api.get("/evaluation", tags=["evaluation"])
def evaluation() -> dict:
    s = get_store()
    return {
        "run_tag": s.run_tag,
        "main_test": _records(s.read_csv("table_main_test.csv")),
        "validation": _records(s.read_csv("table_validation.csv")),
        "all_origins": _records(s.read_csv("runs_all_origins.csv")),
        "cumulative_horizon": _records(s.read_csv("table_cumulative_horizon.csv")),
        "by_horizon_bucket": _records(s.read_csv("table_by_horizon_bucket.csv")),
        "wape_by_h": _records(s.read_csv("wape_by_h.csv")),
        "by_demand_class": _records(s.read_csv("table_by_demand_class.csv")),
        "by_volume_tier": _records(s.read_csv("table_by_volume_tier.csv")),
        "dm_tests": _records(s.read_csv("dm_tests_pairwise.csv")),
        "wilcoxon_vs_arima": _records(s.read_csv("wilcoxon_vs_arima.csv")),
        "statistical_tests": _clean(s.read_json("statistical_tests.json")),
        "residual_analysis": _records(s.read_csv("residual_analysis.csv")),
        "bias_by_weekday": _records(s.read_csv("bias_by_weekday.csv")),
        "ablation": _records(s.read_csv("ablation_study.csv")),
        "model_selection": _clean(s.read_json("model_selection.json")),
        "feature_importance": _records(s.read_csv("lightgbm_feature_importance.csv").head(20)),
        "note": "WRMSSE is an adapted 3-level version (total, demand class, SKU), not the official 12-level M5 metric.",
    }


# ---- inventory --------------------------------------------------------------
def _params(req: InventoryRequest) -> InventoryParams:
    base = load_inventory_config()
    over = {k: v for k, v in req.model_dump().items() if v is not None and k in InventoryParams.__dataclass_fields__}
    try:
        return InventoryParams.from_dict(base | over)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _price(i: int, end: int) -> float:
    s = get_store()
    p = s.panel.P[i, max(0, end - 56): end]
    p = p[~np.isnan(p)]
    return float(np.median(p)) if len(p) else float(s.panel.meta.iloc[i]["median_price"])


@api.post("/inventory/optimize", response_model=InventoryResponse, tags=["inventory"])
def inventory_optimize(req: InventoryRequest) -> InventoryResponse:
    s = get_store()
    i = s.check_sku(req.sku)
    if req.model not in s.available_models(req.mode):
        raise HTTPException(503, f"Model '{req.model}' has no trained artifact for mode '{req.mode}'")
    params = _params(req)
    H = s.cfg["experiment"]["horizon"]
    fc = s.forecast(req.model, [req.sku], req.mode, H)[0]
    end = s.test_origin + 1 if req.mode == "backtest" else s.panel.n_days
    hist = s.panel.Y[i, :end]
    actual = s.panel.Y[i, s.test_origin + 1: s.test_origin + 1 + H] if req.mode == "backtest" else None
    past = s.past_windows(req.model, i, end - 1)
    rec = recommend(hist, _price(i, end), fc, params, past, req.ss_method, req.current_inventory, actual)
    rec["error_source"] = f"out-of-sample errors of {req.model} in {len(past)} earlier backtest window(s) ending on or before the origin"
    origin_date, dates = _origin_and_dates(req.mode, H)
    rid = db.log_prediction("inventory", req.sku, req.model, req.model_dump(),
                            {k: rec[k] for k in ("safety_stock", "reorder_point", "order_up_to_level", "recommended_order_qty", "stockout_risk_lead_time")})
    return InventoryResponse(sku=req.sku, model=req.model, mode=req.mode, origin_date=origin_date, dates=dates.strftime("%Y-%m-%d").tolist(),
                             forecast=np.round(fc, 3).tolist(), actual=None if actual is None else actual.tolist(), recommendation=_clean(rec), request_id=rid)


_risk_cache: dict[tuple, list[dict]] = {}


@api.get("/inventory/risk", tags=["inventory"])
def inventory_risk(model: str = "lightgbm", mode: str = Query("future", pattern="^(backtest|future)$"),
                   service_level: float = Query(0.95, ge=0.5, lt=1.0), limit: int = Query(100, ge=1, le=2000),
                   ss_method: str = Query("empirical", pattern="^(empirical|normal)$"),
                   sort_by: str = Query("stockout_risk_lead_time", pattern="^(stockout_risk_lead_time|days_of_cover|recommended_order_value|forecast_total)$")) -> dict:
    """Portfolio view: policy parameters and risk flags for every SKU."""
    s = get_store()
    if model not in s.available_models(mode):
        raise HTTPException(503, f"Model '{model}' has no trained artifact for mode '{mode}'")
    key = (model, mode, service_level, ss_method)
    if key not in _risk_cache:
        params = InventoryParams.from_dict(load_inventory_config() | {"service_level": service_level})
        H = s.cfg["experiment"]["horizon"]
        skus = list(s.panel.sku_ids)
        F = s.forecast(model, skus, mode, H)
        end = s.test_origin + 1 if mode == "backtest" else s.panel.n_days
        rows = []
        for i, sku in enumerate(skus):
            hist = s.panel.Y[i, :end]
            price = _price(i, end)
            r = recommend(hist, price, F[i], params, s.past_windows(model, i, end - 1), ss_method)
            rows.append({"sku": sku, "description": s.panel.meta.iloc[i]["description"], "demand_class": s.panel.meta.iloc[i]["demand_class"],
                         "price": price, "forecast_total": r["forecast_total"], "current_inventory": r["current_inventory"],
                         "safety_stock": r["safety_stock"], "reorder_point": r["reorder_point"], "order_up_to_level": r["order_up_to_level"],
                         "recommended_order_qty": r["recommended_order_qty"], "recommended_order_value": r["recommended_order_qty"] * price * params.unit_cost_ratio,
                         "stockout_risk_lead_time": r["stockout_risk_lead_time"], "days_of_cover": r["days_of_cover"], "overstock_flag": r["overstock_flag"]})
        _risk_cache[key] = rows
    rows = _risk_cache[key]
    df = pd.DataFrame(rows).sort_values(sort_by, ascending=sort_by == "days_of_cover")
    summary = {"n_skus": len(df), "high_stockout_risk_skus": int((df.stockout_risk_lead_time > 0.5).sum()),
               "overstock_skus": int(df.overstock_flag.sum()), "total_recommended_order_value": float(df.recommended_order_value.sum())}
    return {"model": model, "mode": mode, "service_level": service_level, "ss_method": ss_method, "summary": summary, "rows": _records(df.head(limit)),
            "note": "Current inventory is an assumption (initial_cover_days × mean recent demand); the dataset has no stock records."}


@api.get("/inventory/summary", tags=["inventory"])
def inventory_summary() -> dict:
    s = get_store()
    return {"summary": _clean(s.read_json("inventory_summary.json")),
            "pooled": _records(s.read_csv("inventory_summary.csv")),
            "by_window": _records(s.read_csv("inventory_by_window.csv")),
            "service_level_grid": _records(s.read_csv("inventory_service_level_grid.csv")),
            "cost_at_matched_fill": _records(s.read_csv("inventory_cost_at_matched_fill.csv")),
            "lead_time_sensitivity": _records(s.read_csv("inventory_sensitivity_lead_time.csv")),
            "wilcoxon": _records(s.read_csv("inventory_wilcoxon_vs_baseline.csv")), "assumptions": load_inventory_config(),
            "note": "All costs use ASSUMED parameters (configs/inventory.yaml); they are not real operating costs."}


# ---- experiments ------------------------------------------------------------
@api.get("/experiments", tags=["experiments"])
def experiments(run_group: str | None = None, limit: int = Query(500, ge=1, le=5000)) -> list[dict]:
    runs = db.list_experiment_runs(limit, run_group)
    out = [{"id": r.id, "run_group": r.run_group, "model": r.model, "origin_date": r.origin_date, "split": r.split,
            "horizon": r.horizon, "n_skus": r.n_skus, "params": r.params, "metrics": r.metrics,
            "train_time_s": r.train_time_s, "infer_time_s": r.infer_time_s, "created_at": r.created_at.isoformat()} for r in runs]
    return _clean(out)


@api.get("/experiments/manifest", tags=["experiments"])
def experiment_manifest() -> dict:
    """Provenance of the served run: git commit, data fingerprint, library versions, split, models."""
    s = get_store()
    return _clean({"run_tag": s.run_tag, "config": s.run_config, "model_manifest": s.manifest})


@api.get("/predictions/log", tags=["experiments"])
def prediction_log(limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    return _clean([{"id": r.id, "kind": r.kind, "sku": r.sku, "model": r.model, "request": r.request, "result_summary": r.result_summary,
                    "created_at": r.created_at.isoformat()} for r in db.list_predictions(limit)])


# ---- about ------------------------------------------------------------------
def _parse_bib(text: str) -> list[dict]:
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", m.group(3), re.M))
        entries.append({"key": m.group(2).strip(), "type": m.group(1), **{k.lower(): v.replace("{", "").replace("}", "") for k, v in fields.items()}})
    return entries


@api.get("/about", tags=["system"])
def about() -> dict:
    s = get_store()
    bib = resolve_path("research/bibliography.bib")
    return _clean({"title": "Machine Learning-Based Demand Forecasting and Inventory Optimization",
                   "data_report": s.data_report, "experiment": s.cfg["experiment"], "inventory_assumptions": load_inventory_config(),
                   "references": _parse_bib(bib.read_text()) if bib.exists() else [],
                   "operating_calendar": s.calendar,
                   "limitations": [
                       "Single retailer, ~12.3 months of history: yearly seasonality cannot be learned from more than one cycle.",
                       "Test windows (mid-Sep to early Dec 2011) cover the pre-Christmas ramp-up; results may not generalise to other periods.",
                       "Demand is approximated by net sales (no stock-out censoring information is available).",
                       "Inventory costs, lead time and stock levels are assumptions; no real inventory data exists in the dataset.",
                       "WRMSSE is adapted to a 3-level hierarchy; values are not comparable with official M5 scores.",
                   ]})


app.include_router(api)
