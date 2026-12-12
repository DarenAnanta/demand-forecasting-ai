"""HTTP client for the backend API (the dashboard never reads files directly)."""
from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
PREFIX = "/api/v1"


class ApiError(RuntimeError):
    pass


def _request(method: str, path: str, **kw) -> Any:
    url = f"{API_URL}{path if path.startswith('/health') else PREFIX + path}"
    try:
        r = httpx.request(method, url, timeout=180, **kw)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc}). Start it with `make api`.") from exc
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r.json()


@st.cache_data(ttl=600, show_spinner=False)
def get(path: str, **params) -> Any:
    return _request("GET", path, params={k: v for k, v in params.items() if v is not None})


def post(path: str, payload: dict) -> Any:
    return _request("POST", path, json=payload)


def guard(fn):
    """Render API errors in the page instead of crashing it."""
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
    return wrapper
