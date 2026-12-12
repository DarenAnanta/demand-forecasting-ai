"""Pydantic request/response models (validated inputs, documented in OpenAPI)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ModelName = Literal["naive", "seasonal_naive", "moving_average", "arima", "random_forest", "xgboost", "lightgbm", "lstm"]
Mode = Literal["backtest", "future"]


class Health(BaseModel):
    status: str
    run_tag: str | None
    n_skus: int
    models_available: list[str]
    models_available_future: list[str] = []


class Product(BaseModel):
    sku: str
    description: str
    demand_class: str
    volume_tier: str
    mean_daily_sales: float
    zero_share: float
    median_price: float


class ProductHistory(BaseModel):
    sku: str
    description: str
    dates: list[str]
    sales: list[float]
    price: list[float | None]


class ForecastRequest(BaseModel):
    sku: str = Field(..., examples=["85123A"])
    model: ModelName = "lightgbm"
    horizon: int = Field(28, ge=1, le=28)
    mode: Mode = Field("backtest", description="backtest: forecast the last test window from its origin with the model fitted at that origin "
                       "(actuals shown); future: forecast after the last observed day with the model refitted on the full history")


class ForecastResponse(BaseModel):
    sku: str
    model: str
    mode: Mode
    origin_date: str
    dates: list[str]
    forecast: list[float]
    actual: list[float] | None = None
    history_dates: list[str]
    history: list[float]
    metrics: dict[str, float] | None = None
    request_id: int | None = None


class InventoryRequest(BaseModel):
    sku: str
    model: ModelName = "lightgbm"
    mode: Mode = "backtest"
    lead_time_days: int | None = Field(None, ge=0, le=14)
    review_period_days: int | None = Field(None, ge=1, le=14)
    service_level: float | None = Field(None, ge=0.5, lt=1.0, description="target fill rate (share of demand served from stock)")
    ss_method: Literal["empirical", "normal"] = Field("empirical", description="safety-stock method (see src/inventory/policy.py)")
    unit_cost_ratio: float | None = Field(None, ge=0, le=1)
    holding_cost_rate_annual: float | None = Field(None, ge=0, le=5)
    ordering_cost: float | None = Field(None, ge=0)
    stockout_penalty_ratio: float | None = Field(None, ge=0, le=10)
    initial_cover_days: float | None = Field(None, ge=0, le=365)
    current_inventory: float | None = Field(None, ge=0, description="On-hand units at the origin; default = initial_cover_days × mean demand")


class InventoryResponse(BaseModel):
    sku: str
    model: str
    mode: Mode
    origin_date: str
    dates: list[str]
    forecast: list[float]
    actual: list[float] | None
    recommendation: dict[str, Any]
    request_id: int | None = None
