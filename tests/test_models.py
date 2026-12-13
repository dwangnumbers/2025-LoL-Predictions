"""Tests for the baselines and the logistic models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

from lolpred import data, features, models

REAL = Path(__file__).resolve().parents[1] / data.DEFAULT_PATH
needs_real = pytest.mark.skipif(not REAL.exists(), reason="data/games.csv not downloaded")


def simulated(n=20_000, seed=0):
    """Early objectives drawn at random, and a winner from known log odds."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {c: rng.choice([-1, 0, 1], size=n, p=[0.45, 0.1, 0.45]) for c in models.EARLY_COLUMNS}
    )
    X["T"] = rng.integers(15, 46, size=n)
    X["pick_1"] = rng.choice([-1, 0, 1], size=n)
    beta = np.array([0.2, 0.7, 0.5, 0.4])
    logit = 0.05 + X[models.EARLY_COLUMNS].to_numpy() @ beta
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, beta


def test_always_blue_predicts_training_rate():
    X, y, _ = simulated(n=1_000)
    m = models.AlwaysBlue().fit(X, y)
    p = m.predict_proba(X)
    assert np.allclose(p[:, 1], y.mean())
    assert np.allclose(p.sum(axis=1), 1)
    assert roc_auc_score(y, p[:, 1]) == 0.5


def test_first_tower_baseline_uses_win_rate_by_first_tower():
    X = pd.DataFrame({"x_firstTower": [1, 1, 1, -1, -1, 0]})
    y = np.array([1, 1, 0, 0, 0, 1])
    m = models.FirstTowerWins().fit(X, y)
    assert m.rates_ == {-1: 0.0, 0: 1.0, 1: pytest.approx(2 / 3)}
    assert list(m.predict(pd.DataFrame({"x_firstTower": [1, -1]}))) == [1, 0]


def test_first_tower_baseline_falls_back_to_overall_rate():
    X = pd.DataFrame({"x_firstTower": [1, -1, 1, -1]})
    y = np.array([1, 0, 1, 1])
    m = models.FirstTowerWins().fit(X, y)
    p = m.predict_proba(pd.DataFrame({"x_firstTower": [0]}))[0, 1]
    assert p == pytest.approx(0.75)


def test_early_logit_recovers_known_coefficients():
    X, y, beta = simulated()
    m = models.early_logit().fit(X, y)
    assert np.allclose(m.named_steps["logit"].coef_[0], beta, atol=0.06)


@pytest.mark.parametrize(
    "make", [models.AlwaysBlue, models.FirstTowerWins, models.early_logit]
)
def test_models_ignore_columns_they_do_not_use(make):
    X, y, _ = simulated(n=2_000)
    m = make().fit(X, y)
    shuffled = X.copy()
    shuffled["T"] = shuffled["T"].sample(frac=1, random_state=1).to_numpy()
    shuffled["pick_1"] = -shuffled["pick_1"]
    assert np.array_equal(m.predict_proba(X), m.predict_proba(shuffled))


@needs_real
def test_early_logit_reproduces_fall_2025_model():
    games = data.load_clean(REAL)
    X = features.early_objectives(games)
    y = games["blue_win"].to_numpy()

    odds = models.objective_odds(models.early_logit().fit(X, y))
    assert odds["x_firstTower"] == pytest.approx(0.660, abs=5e-4)
    assert odds["x_firstDragon"] == pytest.approx(0.636, abs=5e-4)

    late = games[games["minutes"] >= 40]
    odds40 = models.objective_odds(
        models.early_logit().fit(features.early_objectives(late), late["blue_win"])
    )
    assert odds40["x_firstTower"] == pytest.approx(0.508, abs=5e-4)
    assert odds40["x_firstDragon"] == pytest.approx(0.553, abs=5e-4)

    # README: 5-fold CV AUC 0.787 on all games (R/04_predict.R).
    cv = KFold(5, shuffle=True, random_state=2025)
    p = cross_val_predict(models.early_logit(), X, y, cv=cv, method="predict_proba")[:, 1]
    assert roc_auc_score(y, p) == pytest.approx(0.787, abs=0.002)
