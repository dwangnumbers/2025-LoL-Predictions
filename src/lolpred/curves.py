"""Calibration and landmark curves on the test games.

Run from the repository root after ``python -m lolpred.run``::

    python -m lolpred.curves

Reads the fitted models and test predictions in ``out/`` and writes
``results/calibration.csv``, ``results/auc_by_minute.csv``,
``results/landmark_curves.csv`` and ``results/crossover.csv``. Nothing is refit, and the test games are
not scored again.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lolpred import data, evaluate, features

OBJECTIVES = {"x_firstTower": "First tower", "x_firstDragon": "First dragon"}

# Crossover reported in the paper (R/05_landmark.R): minute 27.0, 95% CI 24.7 to 29.0.
PAPER_CROSSOVER = (27.0, 24.7, 29.0)


def calibration_table(y, p, bins=10):
    """Mean predicted and observed blue win rate in each decile of ``p``."""
    frame = pd.DataFrame({"p": np.asarray(p), "y": np.asarray(y)})
    frame["bin"] = pd.qcut(frame["p"], bins, labels=False, duplicates="drop")
    out = frame.groupby("bin").agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
    )
    return out.reset_index()


def calibration_error(table):
    """Expected calibration error: |predicted - observed|, weighted by bin size."""
    return float(np.average((table["predicted"] - table["observed"]).abs(), weights=table["n"]))


def auc_by_minute(pred, models):
    """Test AUC of each model among games still going at each landmark minute."""
    rows = []
    for T, s in pred.groupby("T"):
        row = {"T": T, "games": len(s)}
        for m in models:
            row[m] = roc_auc_score(s["blue_win"], s[m])
        rows.append(row)
    return pd.DataFrame(rows)


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def objective_effects(model, X, objectives=OBJECTIVES):
    """Each row's model-implied value of each objective, in log odds.

    For every row the objective is set to +1 (blue took it) and to -1 (red
    took it), everything else unchanged; half the difference in predicted
    log odds is on the same scale as a coefficient of the paper's
    team-relative logistic regression.
    """
    out = {}
    for col in objectives:
        hi, lo = X.copy(), X.copy()
        hi[col], lo[col] = 1, -1
        out[col] = 0.5 * (
            _logit(model.predict_proba(hi)[:, 1]) - _logit(model.predict_proba(lo)[:, 1])
        )
    return pd.DataFrame(out, index=X.index)


def crossover(minutes, gap):
    """First minute where ``gap`` turns positive, interpolated as in R/05_landmark.R.

    Returns NaN if the gap never turns positive, and the first minute if it
    starts positive.
    """
    minutes, gap = np.asarray(minutes, dtype=float), np.asarray(gap, dtype=float)
    k = np.flatnonzero(gap > 0)
    if len(k) == 0:
        return np.nan
    k = k[0]
    if k == 0:
        return minutes[0]
    return minutes[k - 1] + (0 - gap[k - 1]) / (gap[k] - gap[k - 1]) * (minutes[k] - minutes[k - 1])


def landmark_curves(effects, T, groups, n_boot=1000, seed=2025):
    """Mean implied value of each objective at each minute, with a game bootstrap.

    Returns the curves (one row per minute) and the crossover minute where
    first dragon becomes worth more than first tower, with a 95% interval
    from resampling test games.

    The model is fitted once and not refit inside the bootstrap, so the
    interval covers only which test games were drawn, not the uncertainty
    in fitting the model. It is much narrower than the paper's interval,
    which refits the logistic regression on every resample.
    """
    frame = effects.assign(T=np.asarray(T))
    minutes = np.sort(frame["T"].unique())

    def curve(weights=None):
        w = np.ones(len(frame)) if weights is None else weights
        num = frame[list(OBJECTIVES)].mul(w, axis=0).groupby(frame["T"]).sum()
        den = pd.Series(w).groupby(frame["T"].to_numpy()).sum()
        return num.div(den, axis=0).loc[minutes]

    point = curve()
    gap = point["x_firstDragon"] - point["x_firstTower"]
    boot_gap, boot_cross = [], []
    for w in evaluate.game_bootstrap_weights(groups, n_boot, seed):
        c = curve(w)
        g = (c["x_firstDragon"] - c["x_firstTower"]).to_numpy()
        boot_gap.append(g)
        boot_cross.append(crossover(minutes, g))
    boot_gap = np.array(boot_gap)
    boot_cross = np.array(boot_cross)

    curves = pd.DataFrame({"T": minutes})
    for col, name in OBJECTIVES.items():
        key = name.lower().replace(" ", "_")
        curves[f"{key}_log_odds"] = point[col].to_numpy()
        curves[f"{key}_win_prob"] = 1 / (1 + np.exp(-point[col].to_numpy()))
    curves["dragon_minus_tower"] = gap.to_numpy()
    curves["gap_lo95"] = np.quantile(boot_gap, 0.025, axis=0)
    curves["gap_hi95"] = np.quantile(boot_gap, 0.975, axis=0)

    found = boot_cross[~np.isnan(boot_cross)]
    cross = {
        "crossover": crossover(minutes, gap.to_numpy()),
        "lo95": np.quantile(found, 0.025) if len(found) else np.nan,
        "hi95": np.quantile(found, 0.975) if len(found) else np.nan,
        "resamples_crossing": len(found),
        "resamples": n_boot,
    }
    return curves, cross


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=data.DEFAULT_PATH)
    parser.add_argument("--out", default="out")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--model", default="Boosting, early objectives + draft + T")
    args = parser.parse_args(argv)

    out, results = Path(args.out), Path(args.results)
    saved = joblib.load(out / "models.joblib")
    pred = pd.read_csv(out / "test_predictions.csv")
    models = list(saved["models"])

    cal = []
    for label, rows in (("every landmark minute", pred), ("minute 15", pred[pred["T"] == 15])):
        for m in models[2:]:  # the two baselines have at most three distinct values
            t = calibration_table(rows["blue_win"], rows[m])
            cal.append(t.assign(model=m, rows=label, ece=calibration_error(t)))
    pd.concat(cal, ignore_index=True).to_csv(results / "calibration.csv", index=False)

    auc_by_minute(pred, models[1:]).to_csv(results / "auc_by_minute.csv", index=False)

    # Rebuild the test feature matrix (same split and vocabulary) to probe the model.
    games = data.load_clean(args.data)
    _, test, _ = features.temporal_split(games)
    rows = features.landmark_rows(test)
    X, _, groups = features.model_matrix(test, rows, saved["vocabulary"])
    effects = objective_effects(saved["models"][args.model], X)
    curves, cross = landmark_curves(effects, X["T"], groups, n_boot=args.n_boot)
    curves.to_csv(results / "landmark_curves.csv", index=False)
    pd.DataFrame([{**cross, "model": args.model, "paper": PAPER_CROSSOVER[0],
                   "paper_lo95": PAPER_CROSSOVER[1], "paper_hi95": PAPER_CROSSOVER[2]}]).to_csv(
        results / "crossover.csv", index=False
    )
    print(curves[curves["T"] % 5 == 0].round(3).to_string(index=False))
    print(cross)


if __name__ == "__main__":
    main()
