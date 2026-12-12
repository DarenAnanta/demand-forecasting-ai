"""Controlled hyperparameter tuning on the VALIDATION origins only.

For each model, trial 0 is the default configuration and further trials are
drawn at random (fixed seed) from ``configs/tuning.yaml``. Every trial is
fitted and evaluated at each validation origin exactly like in the final
experiment (same backtest engine); the configuration with the lowest mean
WRMSSE is written to ``configs/tuned.yaml``. Test origins are never used.

PyTorch models must be tuned in a separate invocation (ISSUE-005)::

    python scripts/tune.py --models moving_average random_forest xgboost lightgbm
    python scripts/tune.py --models lstm
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.forecasting.backtest import run_backtest  # noqa: E402
from src.forecasting.data_access import level_groups, load_panel  # noqa: E402
from src.forecasting.origins import split_origins  # noqa: E402
from src.models.registry import TORCH_MODELS, build_model  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

log = get_logger("tune")
OUT = resolve_path("experiments/tuning")


def candidate_configs(space: dict[str, list], n_trials: int, default: dict, seed: int) -> list[dict]:
    """Trial 0 = defaults (restricted to tuned keys); then distinct random grid points."""
    keys = sorted(space)
    grid = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    first = {k: default.get(k, space[k][0]) for k in keys}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(grid))
    out = [first]
    for i in order:
        if len(out) >= n_trials:
            break
        if grid[i] != first:
            out.append(grid[i])
    return out


def main() -> None:
    cfg = load_config()
    tcfg = yaml.safe_load(resolve_path("configs/tuning.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    if {m in TORCH_MODELS for m in args.models} == {True, False}:
        raise SystemExit("Tune PyTorch models in a separate invocation (OpenMP conflict, ISSUE-005).")

    set_seed(cfg["seed"])
    panel = load_panel()
    origins = split_origins(panel.n_days, cfg["experiment"])["validation"]
    horizon = cfg["experiment"]["horizon"]
    log.info("Tuning on validation origins %s (%d SKUs)", [str(panel.dates[o].date()) for o in origins], panel.n_skus)
    OUT.mkdir(parents=True, exist_ok=True)
    tuned_path = resolve_path(cfg.get("tuned_params_file", "configs/tuned.yaml"))
    tuned = yaml.safe_load(tuned_path.read_text()) if tuned_path.exists() else {}
    tuned = tuned or {}
    tuned.setdefault("models", {})

    for model in args.models:
        default = dict(cfg["models"].get(model, {}) or {})
        trials = candidate_configs(tcfg["space"][model], tcfg["n_trials"][model], default, tcfg["seed"])
        rows = []
        for i, params in enumerate(trials):
            t0 = time.perf_counter()
            res = run_backtest(panel, lambda n, p=params: build_model(n, cfg, p), [model], origins, horizon, level_groups(panel))
            m = pd.DataFrame([r["metrics"] for r in res.runs])
            row = {"trial": i, **params, "WRMSSE": m["WRMSSE"].mean(), "RMSSE": m["RMSSE"].mean(), "WAPE": m["WAPE"].mean(),
                   "MAE": m["MAE"].mean(), "WRMSSE_by_origin": json.dumps([round(v, 4) for v in m["WRMSSE"]]),
                   "seconds": time.perf_counter() - t0}
            rows.append(row)
            log.info("%s trial %d %s -> WRMSSE %.4f (%.0fs)", model, i, params, row["WRMSSE"], row["seconds"])
        df = pd.DataFrame(rows).sort_values(tcfg["selection_metric"])
        df.to_csv(OUT / f"{model}_trials.csv", index=False)
        best = {k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[0][list(tcfg["space"][model])].items()}
        tuned["models"][model] = best
        tuned.setdefault("selection", {})[model] = {
            "metric": tcfg["selection_metric"], "value": float(df.iloc[0][tcfg["selection_metric"]]),
            "default_value": float(df[df.trial == 0][tcfg["selection_metric"]].iloc[0]), "n_trials": len(df),
            "validation_origins": [str(panel.dates[o].date()) for o in origins],
        }
        log.info("%s best: %s", model, best)
        tuned_path.write_text("# Written by scripts/tune.py - selected on validation origins only.\n"
                              + yaml.safe_dump(tuned, sort_keys=True))


if __name__ == "__main__":
    main()
