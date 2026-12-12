"""Fill the configured database (SQLite or PostgreSQL) with the runs of a result folder.

Idempotent; used by docker-compose (``init`` service) and safe to run repeatedly::

    python scripts/sync_runs_to_db.py            # tag from artifacts/LATEST_RUN
    python scripts/sync_runs_to_db.py --tag v2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.storage import db  # noqa: E402
from src.utils.config import artifacts_dir  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

log = get_logger("sync_runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or (artifacts_dir() / "LATEST_RUN").read_text().strip()
    rdir = artifacts_dir() / "results" / tag
    cfg_file = rdir / "config.json"
    test = json.loads(cfg_file.read_text()).get("split", {}).get("test") if cfg_file.exists() else None
    n = db.sync_runs_from_results(rdir, tag, test)
    log.info("Inserted %d runs for '%s' into %s (now %d runs in group)", n, tag, db.database_url().split("@")[-1], db.count_runs(tag))


if __name__ == "__main__":
    main()
