#!/usr/bin/env bash
# Local demo launcher: FastAPI backend + Streamlit dashboard on the real v2 artifacts.
#
#   scripts/demo.sh start     # check prerequisites, start API + dashboard in the background
#   scripts/demo.sh status    # show what is running and the health check
#   scripts/demo.sh stop      # stop the processes started by this script
#   scripts/demo.sh check     # prerequisites only
#
# Safety: the research data and results are only READ. The demo writes to a separate SQLite
# database (artifacts/demo/dfai_demo.db) and to logs in artifacts/demo/, so demo requests never
# touch artifacts/dfai.db or any file in data/, experiments/results/ or artifacts/results/.
# Ports are bound to 127.0.0.1 only. Override with API_PORT / UI_PORT, e.g.
#   API_PORT=8100 UI_PORT=8601 scripts/demo.sh start
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-.venv/bin/python}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"
DEMO_DIR="artifacts/demo"
API_PID="$DEMO_DIR/api.pid"
UI_PID="$DEMO_DIR/dashboard.pid"
export DATABASE_URL="${DATABASE_URL:-sqlite:///$ROOT/$DEMO_DIR/dfai_demo.db}"

ok()   { printf '  \033[32mOK\033[0m   %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; FAILED=1; }

check() {
  FAILED=0
  echo "Prerequisites"
  [[ -x "$PY" ]] && ok "Python venv ($("$PY" --version 2>&1))" || fail "no $PY: run 'make setup'"
  for f in data/processed/panel.parquet data/processed/sku_meta.parquet data/processed/data_report.json; do
    [[ -f "$f" ]] && ok "$f" || fail "$f missing: run 'make data'"
  done
  local tag; tag="$(cat artifacts/LATEST_RUN 2>/dev/null || true)"
  [[ -n "$tag" ]] && ok "served run tag: $tag (artifacts/LATEST_RUN)" || fail "artifacts/LATEST_RUN missing: run 'make experiment'"
  [[ -f "artifacts/models/$tag/manifest.json" ]] && ok "trained models: artifacts/models/$tag/" || fail "no artifacts/models/$tag/manifest.json"
  [[ -d "artifacts/results/$tag" ]] && ok "backtest predictions: artifacts/results/$tag/" || fail "no artifacts/results/$tag/"
  for f in experiments/results/RESULTS.md experiments/results/table_main_test.csv experiments/results/inventory_summary.json; do
    [[ -f "$f" ]] && ok "$f" || fail "$f missing: run 'make evaluate inventory'"
  done
  return $FAILED
}

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

start() {
  check || { echo "Fix the failures above first."; exit 1; }
  mkdir -p "$DEMO_DIR"
  for p in "$API_PORT" "$UI_PORT"; do
    if port_busy "$p"; then
      echo "Port $p is already in use:"; lsof -nP -iTCP:"$p" -sTCP:LISTEN | tail -n +2
      echo "Stop that process, or choose other ports: API_PORT=8100 UI_PORT=8601 $0 start"; exit 1
    fi
  done
  echo "Starting API on http://127.0.0.1:$API_PORT (database: $DATABASE_URL)"
  nohup "$PY" -m uvicorn app.backend.main:app --host 127.0.0.1 --port "$API_PORT" >"$DEMO_DIR/api.log" 2>&1 &
  echo $! >"$API_PID"
  for _ in $(seq 1 90); do
    curl -fsS "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1 && break
    alive "$API_PID" || { echo "API exited; see $DEMO_DIR/api.log"; tail -20 "$DEMO_DIR/api.log"; exit 1; }
    sleep 1
  done
  curl -fsS "http://127.0.0.1:$API_PORT/health" >/dev/null || { echo "API did not become healthy; see $DEMO_DIR/api.log"; exit 1; }
  ok "API healthy"
  echo "Starting dashboard on http://127.0.0.1:$UI_PORT"
  API_URL="http://127.0.0.1:$API_PORT" nohup "$PY" -m streamlit run app/frontend/app.py \
    --server.port "$UI_PORT" --server.address 127.0.0.1 --server.headless true >"$DEMO_DIR/dashboard.log" 2>&1 &
  echo $! >"$UI_PID"
  for _ in $(seq 1 60); do
    curl -fsS "http://127.0.0.1:$UI_PORT/_stcore/health" >/dev/null 2>&1 && break
    alive "$UI_PID" || { echo "Dashboard exited; see $DEMO_DIR/dashboard.log"; tail -20 "$DEMO_DIR/dashboard.log"; exit 1; }
    sleep 1
  done
  curl -fsS "http://127.0.0.1:$UI_PORT/_stcore/health" >/dev/null || { echo "Dashboard did not start; see $DEMO_DIR/dashboard.log"; exit 1; }
  ok "dashboard up"
  echo
  echo "  Dashboard : http://127.0.0.1:$UI_PORT"
  echo "  API docs  : http://127.0.0.1:$API_PORT/docs"
  echo "  Logs      : $DEMO_DIR/api.log, $DEMO_DIR/dashboard.log"
  echo "  Stop      : $0 stop"
}

status() {
  for n in api dashboard; do
    f="$DEMO_DIR/$n.pid"
    if alive "$f"; then ok "$n running (pid $(cat "$f"))"; else echo "  --   $n not running (from this script)"; fi
  done
  curl -fsS "http://127.0.0.1:$API_PORT/health" 2>/dev/null && echo || echo "  API not reachable on :$API_PORT"
}

stop() {
  for n in dashboard api; do
    f="$DEMO_DIR/$n.pid"
    if alive "$f"; then
      pid="$(cat "$f")"
      kill "$pid"
      for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done  # wait until the port is free
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
      ok "stopped $n (pid $pid)"
    else
      echo "  --   $n was not running (from this script)"
    fi
    rm -f "$f"
  done
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  check) check ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
