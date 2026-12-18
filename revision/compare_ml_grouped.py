"""Reconstructed LOSO protocol, not the lost STAGE-010 implementation.

Entire scenarios are held out. All scalers and tuning are train-only.
The candidate grids/scoring below are reconstruction decisions.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from src.learning.extreme_learning_machine import ExtremeLearningMachineRegressor
from src.simulation.dataset_generator import (
    FEATURE_COLUMNS, TARGET_COLUMNS, POLICY_FEATURE_COLUMNS, POLICY_TARGET_COLUMN,
)

SEED = 42
ANGLE = np.deg2rad(12)
RATE_STEP = np.deg2rad(60) * 0.05


def project(pred, previous):
    return np.clip(np.clip(pred, previous - RATE_STEP, previous + RATE_STEP),
                   -ANGLE, ANGLE)


def fit_predict(model, params, x, y, xt):
    if model == "Zero":
        return np.zeros((len(xt), y.shape[1])), False
    if model == "Mean":
        return np.tile(y.mean(axis=0), (len(xt), 1)), False
    if model == "ELM":
        est = ExtremeLearningMachineRegressor(random_state=SEED, **params)
        return est.fit(x, y).predict(xt), False
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y)
    est = (Ridge(**params) if model == "Ridge" else
           MLPRegressor(random_state=SEED, solver="lbfgs", activation="relu",
                        max_iter=500, **params))
    yt = sy.transform(y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est.fit(sx.transform(x), yt.ravel() if y.shape[1] == 1 else yt)
    pred = sy.inverse_transform(np.asarray(est.predict(sx.transform(xt))).reshape(len(xt), -1))
    return pred, any(issubclass(w.category, ConvergenceWarning) for w in caught)


def candidates(model, task):
    if model == "Ridge":
        return [{"alpha": 0.01}]
    if model == "ELM":
        hidden = [30, 55, 100, 150] if task == "error" else [55, 100, 150, 250]
        return [dict(hidden_neurons=h, regularization=r)
                for h, r in product(hidden, [0.001, 0.01, 0.1, 1.0, 10.0])]
    if model == "ReLU":
        return [dict(hidden_layer_sizes=h, alpha=a)
                for h, a in product([(32,), (10,) * 5], [0.001, 0.01, 0.1])]
    return [{}]


def select(model, task, x, y, groups):
    grid = candidates(model, task)
    if len(grid) == 1:
        return grid[0]
    scores = []
    for params in grid:
        losses = []
        for held in np.unique(groups):
            val = groups == held
            pred, _ = fit_predict(model, params, x[~val], y[~val], x[val])
            scale = StandardScaler().fit(y[~val]).scale_
            losses.append(np.mean(((pred - y[val]) / scale) ** 2))
        scores.append(np.mean(losses))
    return grid[int(np.argmin(scores))]


def run(csv, out, include_relu):
    df = pd.read_csv(csv)
    groups = df.scenario.to_numpy()
    assert len(np.unique(groups)) == 5, "Expected the five baseline scenarios"
    models = ["Zero", "Mean", "Ridge", "ELM"] + (["ReLU"] if include_relu else [])
    rows, predictions = [], []
    for task, features, targets in [
        ("error", FEATURE_COLUMNS, TARGET_COLUMNS),
        ("policy", POLICY_FEATURE_COLUMNS, [POLICY_TARGET_COLUMN]),
    ]:
        x, y = df[features].to_numpy(float), df[targets].to_numpy(float)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        for held in sorted(set(groups)):
            test = groups == held
            for model in models:
                params = select(model, task, x[~test], y[~test], groups[~test])
                pred, nonconverged = fit_predict(model, params, x[~test], y[~test], x[test])
                variants = {"raw": pred}
                prev = df.loc[test, "previous_steering"].to_numpy()
                if task == "policy":
                    variants["projected"] = project(pred[:, 0], prev)[:, None]
                for variant, values in variants.items():
                    for j, target in enumerate(targets):
                        actual = y[test, j]
                        error = values[:, j] - actual
                        row = dict(task=task, model=model, fold=held, variant=variant,
                                   target=target, n=len(actual), rmse=float(np.sqrt(np.mean(error**2))),
                                   mae=float(np.mean(abs(error))), r2=float(r2_score(actual, values[:, j])),
                                   params=json.dumps(params), convergence_warning=nonconverged)
                        if task == "policy":
                            row.update(angle_violations=int(np.sum(abs(values[:, j]) > ANGLE + 1e-9)),
                                       rate_violations=int(np.sum(abs(values[:, j] - prev) > RATE_STEP + 1e-9)))
                            if variant == "projected":
                                assert row["angle_violations"] == row["rate_violations"] == 0
                        rows.append(row)
                        predictions.extend(dict(task=task, model=model, fold=held, variant=variant,
                                                target=target, row=int(i), actual=float(a), predicted=float(p))
                                           for i, a, p in zip(df.index[test], actual, values[:, j]))
                print(task, held, model, params, "warning:", nonconverged, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "folds.csv", index=False)
    pred = pd.DataFrame(predictions)
    pred.to_csv(out / "predictions.csv", index=False)
    pred["sq"] = (pred.actual - pred.predicted)**2
    summary = pred.groupby(["task", "model", "variant", "target"]).sq.mean().pow(0.5).rename("rmse_si").reset_index()
    summary["rmse_display"] = np.where(summary.task == "policy", np.rad2deg(summary.rmse_si), summary.rmse_si * 1000)
    summary["unit"] = np.where(summary.task == "policy", "deg", np.where(summary.target.str.startswith("lateral"), "mm", "mrad"))
    summary.to_csv(out / "pooled_rmse.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(dict(provenance="RECONSTRUCTED (not historical)",
        csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(), seed=SEED, relu=include_relu,
        tuning="inner LOSO; mean normalized squared error, equally weighted scenario folds",
        relu_max_iter=500, policy_projection="teacher previous_steering; not closed-loop",
        n=len(df), groups=sorted(set(groups))), indent=2))
    print(summary.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("data/predictive_error_dataset.csv"))
    p.add_argument("--out", type=Path, default=Path("results/revision/grouped"))
    p.add_argument("--relu", action="store_true", help="Include costlier non-convex ReLU grid")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.csv, args.out, args.relu)


if __name__ == "__main__":
    main()
