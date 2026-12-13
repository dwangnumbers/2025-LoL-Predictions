"""Tests for calibration and landmark curves."""

import numpy as np
import pandas as pd
import pytest

from lolpred import curves, models


def test_calibration_table_of_calibrated_predictions():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 50_000)
    y = (rng.random(len(p)) < p).astype(int)
    t = curves.calibration_table(y, p)
    assert len(t) == 10 and t["n"].sum() == len(p)
    assert curves.calibration_error(t) < 0.01


def test_calibration_error_of_overconfident_predictions():
    t = pd.DataFrame({"predicted": [0.2, 0.8], "observed": [0.3, 0.7], "n": [10, 30]})
    assert curves.calibration_error(t) == pytest.approx(0.1)


def test_crossover_matches_r_interpolation():
    minutes = np.arange(15, 21)
    gap = np.array([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3])
    assert curves.crossover(minutes, gap) == pytest.approx(17.5)
    assert np.isnan(curves.crossover(minutes, -np.abs(gap)))
    assert curves.crossover(minutes, np.abs(gap)) == 15


def test_objective_effects_equal_logistic_coefficients():
    rng = np.random.default_rng(1)
    n = 5_000
    X = pd.DataFrame({c: rng.choice([-1, 0, 1], n) for c in models.EARLY_COLUMNS})
    X["T"] = 20
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.7 * X["x_firstTower"] + 0.4 * X["x_firstDragon"])))).astype(int)
    m = models.early_logit().fit(X, y)
    eff = curves.objective_effects(m, X)
    coef = dict(zip(models.EARLY_COLUMNS, m.named_steps["logit"].coef_[0]))
    assert np.allclose(eff["x_firstTower"], coef["x_firstTower"])
    assert np.allclose(eff["x_firstDragon"], coef["x_firstDragon"])


def test_landmark_curves_find_known_crossover():
    minutes = np.repeat(np.arange(15, 46), 200)
    game = np.tile(np.arange(200), 31)
    tower = 0.6 - 0.02 * (minutes - 15)  # 0.6 at 15, 0.0 at 45
    dragon = np.full(len(minutes), 0.3)  # equal to tower at minute 30
    effects = pd.DataFrame({"x_firstTower": tower, "x_firstDragon": dragon})
    c, cross = curves.landmark_curves(effects, minutes, game, n_boot=50)
    assert list(c["T"]) == list(range(15, 46))
    assert cross["crossover"] == pytest.approx(30.0, abs=1.0)
    assert c.loc[c["T"] == 15, "first_tower_win_prob"].item() == pytest.approx(1 / (1 + np.exp(-0.6)))
    assert cross["resamples_crossing"] == 50
    assert (c["gap_lo95"] <= c["dragon_minus_tower"] + 1e-12).all()


def test_auc_by_minute():
    pred = pd.DataFrame({
        "T": [15, 15, 15, 15, 20, 20],
        "blue_win": [1, 0, 1, 0, 1, 0],
        "m": [0.9, 0.1, 0.8, 0.2, 0.2, 0.8],
    })
    a = curves.auc_by_minute(pred, ["m"])
    assert list(a["m"]) == [1.0, 0.0]
    assert list(a["games"]) == [4, 2]
