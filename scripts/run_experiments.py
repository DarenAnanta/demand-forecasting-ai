"""Run the rolling-origin forecasting experiment.

Origins: the validation origins (used for tuning and as forecast-error history
for the inventory policy) and the test origins (final evaluation). Every model
is re-fitted at every origin on the point-in-time history.

Examples
--------
Dev smoke test (100 SKUs, fast models, last test origin)::

    python scripts/run_experiments.py --n-skus 100 --models naive lightgbm --split test --origins -1 --tag dev --no-mlflow

Final experiment (all SKUs, main models, all origins, versioned models)::

    python scripts/run_experiments.py --tag v2 --save-models --refit-full

Outputs: ``artifacts/results/<tag>/`` (raw predictions, runs, scales, config)
and with ``--save-models`` ``artifacts/models/<tag>/{backtest,production}/``
plus ``manifest.json`` (git commit, data hash, library versions).
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.forecasting.backtest import run_backtest  # noqa: E402
from src.forecasting.data_access import level_groups, load_panel  # noqa: E402
from src.forecasting.origins import split_origins  # noqa: E402
from src.models.registry import MAIN_MODELS, TORCH_MODELS, build_model  # noqa: E402
from src.storage import db  # noqa: E402
from src.utils.config import artifacts_dir, load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.provenance import provenance, write_json  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.utils.tracking import Tracker  # noqa: E402

log = get_logger("run_experiments")


def main() -> None:
    cfg = load_config()
    e = cfg["experiment"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=e.get("models", MAIN_MODELS))
    ap.add_argument("--split", choices=["all", "validation", "test"], default="all")
    ap.add_argument("--n-skus", type=int, default=0, help="random SKU subset for development (0 = all)")
    ap.add_argument("--origins", nargs="+", type=int, default=None, help="positions in the selected origin list, e.g. -1")
    ap.add_argument("--tag", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--save-models", action="store_true", help="save models fitted at the last test origin")
    ap.add_argument("--refit-full", action="store_true", help="also fit on the full history (production models)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    # Torch models run in a child process started after this one finishes
    # (OpenMP conflict, ISSUE-005; sequential -> no CPU contention in timings).
    torch_models = [m for m in args.models if m in TORCH_MODELS]
    other_models = [m for m in args.models if m not in TORCH_MODELS]
    child_cmd = None
    if torch_models and other_models:
        child_cmd = [sys.executable, __file__, "--models", *torch_models, "--tag", args.tag, "--n-skus", str(args.n_skus),
                     "--split", args.split]
        child_cmd += ["--origins", *map(str, args.origins)] if args.origins else []
        child_cmd += [f for f, on in (("--save-models", args.save_models), ("--refit-full", args.refit_full),
                                      ("--no-mlflow", args.no_mlflow)) if on]
        args.models = other_models

    set_seed(cfg["seed"])
    panel = load_panel()
    if args.n_skus:
        rng = np.random.default_rng(cfg["seed"])
        panel = panel.select(sorted(rng.choice(panel.sku_ids, size=args.n_skus, replace=False)))
    split = split_origins(panel.n_days, e)
    origins = {"all": split["validation"] + split["test"], "validation": split["validation"], "test": split["test"]}[args.split]
    if args.origins:
        origins = [origins[i] for i in args.origins]
    log.info("Run '%s': %d SKUs, origins %s, models %s", args.tag, panel.n_skus,
             [str(panel.dates[o].date()) for o in origins], args.models)

    out = artifacts_dir() / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    model_dir = artifacts_dir() / "models" / args.tag
    tracker = Tracker(e["mlflow_experiment"], enabled=not args.no_mlflow)
    role = {o: ("validation" if o in split["validation"] else "test") for o in origins}

    def on_run(run: dict, model) -> None:
        run["split"] = role[run["origin"]]
        db.add_experiment_run(run_group=args.tag, **run)
        tracker.log_run(f"{run['model']}@{run['origin_date']}",
                        run["params"] | {"n_skus": run["n_skus"], "horizon": run["horizon"], "split": run["split"]},
                        run["metrics"] | {"train_time_s": run["train_time_s"], "infer_time_s": run["infer_time_s"]},
                        {"run_group": args.tag, "model": run["model"], "origin": run["origin_date"], "split": run["split"]})

    save_dir = (model_dir / "backtest") if args.save_models and origins[-1] == split["test"][-1] else None
    res = run_backtest(panel, lambda n: build_model(n, cfg), args.models, origins, e["horizon"], level_groups(panel),
                       on_run=on_run, save_dir=save_dir)

    for m in args.models:  # one file per model so separate processes can share a run folder
        res.predictions[res.predictions["model"] == m].to_parquet(out / f"predictions_{m}.parquet", index=False)
        (out / f"runs_{m}.json").write_text(json.dumps([r for r in res.runs if r["model"] == m], indent=2, default=float))
    res.scales.to_parquet(out / "scales.parquet", index=False)
    (out / f"extras_{'_'.join(args.models)}.json").write_text(json.dumps(res.extras, indent=2, default=float))
    write_json(out / "config.json", {"config": cfg, "args": vars(args), "origins": origins,
                                     "split": {k: [int(o) for o in v] for k, v in split.items()},
                                     "provenance": provenance()})

    if args.refit_full:  # production models: fitted on all data, used for forecasts beyond the data
        for m in args.models:
            t0 = time.perf_counter()
            model = build_model(m, cfg).fit(panel)
            (model_dir / "production").mkdir(parents=True, exist_ok=True)
            model.save(model_dir / "production" / f"{m}.joblib")
            log.info("production model %s fitted on full history in %.1fs", m, time.perf_counter() - t0)

    if child_cmd is not None:
        rc = subprocess.run(child_cmd).returncode
        if rc != 0:
            raise SystemExit(f"Torch model subprocess failed with exit code {rc}")
    if args.save_models and not args.n_skus:
        write_json(model_dir / "manifest.json", provenance({
            "tag": args.tag, "test_origin": int(split["test"][-1]), "test_origin_date": str(panel.dates[split["test"][-1]].date()),
            "models": sorted(p.stem for p in (model_dir / "backtest").glob("*.joblib")),
            "production_models": sorted(p.stem for p in (model_dir / "production").glob("*.joblib")),
            "model_params": {m: cfg["models"].get(m, {}) for m in MAIN_MODELS}, "tuned_models": cfg.get("_tuned_models", []),
        }))
        (artifacts_dir() / "LATEST_RUN").write_text(args.tag)
    log.info("Saved results to %s", out)


if __name__ == "__main__":
    main()
