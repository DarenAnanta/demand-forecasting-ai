"""Run the rolling-origin forecasting experiment.

Examples
--------
Dev smoke test (100 SKUs, fast models, last origin only)::

    python scripts/run_experiments.py --n-skus 100 --models naive seasonal_naive lightgbm --origins -1 --tag dev

Full experiment (all SKUs, all models, 3 origins; saves models of the last origin)::

    python scripts/run_experiments.py --tag main --save-models
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.forecasting.backtest import run_backtest  # noqa: E402
from src.forecasting.data_access import level_groups, load_panel  # noqa: E402
from src.forecasting.origins import backtest_origins  # noqa: E402
from src.models.registry import TORCH_MODELS, build_model  # noqa: E402
from src.storage import db  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.utils.tracking import Tracker  # noqa: E402

log = get_logger("run_experiments")


def main() -> None:
    cfg = load_config()
    e = cfg["experiment"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=e["models"])
    ap.add_argument("--n-skus", type=int, default=0, help="random SKU subset for development (0 = all)")
    ap.add_argument("--origins", nargs="+", type=int, default=None, help="positions in the origin list, e.g. -1")
    ap.add_argument("--tag", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    # Torch models run in a child process (OpenMP conflict, ISSUE-005).
    torch_models = [m for m in args.models if m in TORCH_MODELS]
    other_models = [m for m in args.models if m not in TORCH_MODELS]
    if torch_models and other_models:
        cmd = [sys.executable, __file__, "--models", *torch_models, "--tag", args.tag, "--n-skus", str(args.n_skus)]
        cmd += ["--origins", *map(str, args.origins)] if args.origins else []
        cmd += ["--save-models"] if args.save_models else []
        cmd += ["--no-mlflow"] if args.no_mlflow else []
        args.models = other_models
        child_cmd = cmd  # started after this process finishes (no CPU contention in timings)
    else:
        child_cmd = None

    set_seed(cfg["seed"])
    panel = load_panel()
    if args.n_skus:
        rng = np.random.default_rng(cfg["seed"])
        panel = panel.select(sorted(rng.choice(panel.sku_ids, size=args.n_skus, replace=False)))
    origins = backtest_origins(panel.n_days, e["horizon"], e["n_origins"], e["origin_step"])
    if args.origins:
        origins = [origins[i] for i in args.origins]
    log.info("Run '%s': %d SKUs, origins %s, models %s", args.tag, panel.n_skus, [str(panel.dates[o].date()) for o in origins], args.models)

    out = artifacts_dir() / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(e["mlflow_experiment"], enabled=not args.no_mlflow)

    def on_run(run: dict, model) -> None:
        db.add_experiment_run(run_group=args.tag, **run)
        tracker.log_run(f"{run['model']}@{run['origin_date']}", run["params"] | {"n_skus": run["n_skus"], "horizon": run["horizon"]},
                        run["metrics"] | {"train_time_s": run["train_time_s"], "infer_time_s": run["infer_time_s"]},
                        {"run_group": args.tag, "model": run["model"], "origin": run["origin_date"]})

    res = run_backtest(panel, lambda n: build_model(n, cfg), args.models, origins, e["horizon"], level_groups(panel),
                       on_run=on_run, save_dir=(artifacts_dir() / "models") if args.save_models else None)

    for m in args.models:  # one file per model so separate processes can share a run folder
        res.predictions[res.predictions["model"] == m].to_parquet(out / f"predictions_{m}.parquet", index=False)
        (out / f"runs_{m}.json").write_text(json.dumps([r for r in res.runs if r["model"] == m], indent=2, default=float))
    res.scales.to_parquet(out / "scales.parquet", index=False)
    (out / f"extras_{'_'.join(args.models)}.json").write_text(json.dumps(res.extras, indent=2, default=float))
    (out / "config.json").write_text(json.dumps({"config": cfg, "args": vars(args), "origins": origins}, indent=2, default=str))
    if child_cmd is not None:
        rc = subprocess.run(child_cmd).returncode
        if rc != 0:
            raise SystemExit(f"Torch model subprocess failed with exit code {rc}")
    if args.save_models:
        (artifacts_dir() / "LATEST_RUN").write_text(args.tag)
    log.info("Saved results to %s", out)


if __name__ == "__main__":
    main()
