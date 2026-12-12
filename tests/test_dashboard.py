"""Dashboard smoke tests: every Streamlit page runs end-to-end against the API.

The API is the FastAPI app on synthetic artifacts (fixture from test_api); the
dashboard's HTTP layer is routed to it in-process, so no server is started.
"""
import pytest
from streamlit.testing.v1 import AppTest

from app.frontend import api_client
from src.utils.config import PROJECT_ROOT
from tests.test_api import client  # noqa: F401  (fixture)

VIEWS = PROJECT_ROOT / "app" / "frontend" / "views"
PAGES = ["overview", "data_explorer", "forecasting", "evaluation", "inventory", "experiments", "about"]


@pytest.fixture
def routed(client, monkeypatch):  # noqa: F811
    def _request(method, path, **kw):
        url = path if path.startswith("/health") else api_client.PREFIX + path
        r = client.request(method, url, **kw)
        if r.status_code >= 400:
            raise api_client.ApiError(f"API error {r.status_code}: {r.json().get('detail')}")
        return r.json()

    monkeypatch.setattr(api_client, "_request", _request)
    api_client.get.clear()
    yield
    api_client.get.clear()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exceptions(routed, page):
    at = AppTest.from_file(str(VIEWS / f"{page}.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.title) == 1


def test_page_shows_api_errors_instead_of_crashing(monkeypatch):
    def down(*_a, **_k):
        raise api_client.ApiError("Cannot reach the API at http://localhost:8000")

    monkeypatch.setattr(api_client, "_request", down)
    api_client.get.clear()
    at = AppTest.from_file(str(VIEWS / "overview.py"), default_timeout=60).run()
    assert not at.exception and "Cannot reach the API" in at.error[0].value
