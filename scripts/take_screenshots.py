"""Dashboard screenshots via the Chrome DevTools Protocol.

Waits (real time) until each Streamlit page stops changing, then captures the full page into
docs/screenshots/. Needs the API and dashboard running and a local Chrome/Chromium.
Usage:  CHROME=/path/to/chrome python scripts/take_screenshots.py [page ...]
Optional: DASHBOARD_URL (default http://localhost:8501), SCREENSHOT_DIR (default docs/screenshots).
"""
import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

OUT = Path(os.environ.get("SCREENSHOT_DIR") or Path(__file__).resolve().parents[1] / "docs" / "screenshots")
BASE = os.environ.get("DASHBOARD_URL", "http://localhost:8501").rstrip("/")
CH = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PROF = tempfile.mkdtemp(prefix="dfai-chrome-")
PAGES = {"overview": "", "data_explorer": "data_explorer", "forecasting": "forecasting", "evaluation": "evaluation",
         "inventory": "inventory", "experiments": "experiments", "about": "about"}

async def main(names):
    proc = subprocess.Popen([CH, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={PROF}",
                             "--remote-debugging-port=9333", "--window-size=1440,1000", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json")); break
            except Exception:
                time.sleep(0.2)
        ws_url = [t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"]
        async with websockets.connect(ws_url, max_size=2**28) as ws:
            n = 0
            async def call(method, **params):
                nonlocal n; n += 1; i = n
                await ws.send(json.dumps({"id": i, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("id") == i:
                        return m.get("result", {})
            for name in names:
                await call("Page.navigate", url=f"{BASE}/{PAGES[name]}")
                last, stable = None, 0
                for _ in range(90):  # up to 45 s
                    await asyncio.sleep(0.5)
                    r = await call("Runtime.evaluate", expression=
                        "JSON.stringify([document.body.innerText.length, document.querySelectorAll('.js-plotly-plot').length,"
                        " !!document.querySelector('[data-testid=stStatusWidget]'), document.documentElement.scrollHeight])", returnByValue=True)
                    v = r["result"]["value"]
                    stable = stable + 1 if v == last and '"false"' not in v and not json.loads(v)[2] else 0
                    last = v
                    if stable >= 6:
                        break
                await asyncio.sleep(1.5)  # plotly transitions
                js = "Math.max(...[...document.querySelectorAll('section, [data-testid=stMain], [data-testid=stAppViewContainer] *')].map(e=>e.scrollHeight))"
                h = await call("Runtime.evaluate", expression=js, returnByValue=True)
                height = min(int(h["result"]["value"]) + 40, 6000)
                await call("Emulation.setDeviceMetricsOverride", width=1440, height=height, deviceScaleFactor=1, mobile=False)
                await asyncio.sleep(2.0)
                shot = await call("Page.captureScreenshot", format="png", captureBeyondViewport=False)
                (OUT / f"{name}.png").write_bytes(base64.b64decode(shot["data"]))
                await call("Emulation.clearDeviceMetricsOverride")
                print(name, last, "height", height, flush=True)
    finally:
        proc.terminate()

asyncio.run(main(sys.argv[1:] or list(PAGES)))
