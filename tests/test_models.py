"""Tests for the baselines and the logistic models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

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
    X["ban_2"] = rng.choice([-1, 0, 1], size=n)
    X["spell_4"] = rng.integers(-5, 6, size=n)
    X["other"] = rng.standard_normal(n)
    beta = np.array([0.2, 0.7, 0.5, 0.4])
    logit = 0.05 + X[models.EARLY_COLUMNS].to_numpy() @ beta + 0.3 * X["pick_1"]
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


def small_ridge():
    return models.draft_ridge(alphas=(1.0, 100.0), n_splits=3)


@pytest.mark.parametrize(
    "make, unused",
    [
        (models.AlwaysBlue, ["T", "pick_1", "ban_2", "spell_4", "other"]),
        (models.FirstTowerWins, ["T", "pick_1", "ban_2", "spell_4", "other"]),
        (models.early_logit, ["T", "pick_1", "ban_2", "spell_4", "other"]),
        (small_ridge, ["T", "other"]),
    ],
)
def test_models_ignore_columns_they_do_not_use(make, unused):
    X, y, _ = simulated(n=2_000)
    m = make().fit(X, y, groups=np.arange(len(X))) if make is small_ridge else make().fit(X, y)
    shuffled = X.copy()
    for c in unused:
        shuffled[c] = shuffled[c].sample(frac=1, random_state=1).to_numpy()
    assert np.array_equal(m.predict_proba(X), m.predict_proba(shuffled))


def test_draft_ridge_uses_early_objectives_and_draft():
    X, y, _ = simulated()
    m = small_ridge().fit(X, y, groups=np.arange(len(X)))
    names = m.best_estimator_.named_steps["columns"].get_feature_names_out()
    assert [n.split("__")[1] for n in names] == models.EARLY_COLUMNS + ["pick_1", "ban_2", "spell_4"]
    coef = dict(zip(names, m.best_estimator_.named_steps["logit"].coef_[0]))
    # pick_1 matters in the simulation; ban_2 and spell_4 are noise.
    assert coef["keep__pick_1"] > 3 * max(abs(coef["keep__ban_2"]), abs(coef["keep__spell_4"]))


def test_draft_ridge_needs_game_ids():
    X, y, _ = simulated(n=500)
    with pytest.raises(ValueError, match="groups"):
        small_ridge().fit(X, y)


def test_draft_ridge_never_splits_a_game_across_tuning_folds():
    X, y, _ = simulated(n=600)
    game = np.repeat(np.arange(200), 3)  # three landmark rows per game
    m = small_ridge().fit(X, y, groups=game)
    for train, held_out in m.cv.split(X, y, game):
        assert not set(game[train]) & set(game[held_out])


def test_draft_ridge_picks_more_shrinkage_for_pure_noise():
    rng = np.random.default_rng(3)
    n = 400
    X = pd.DataFrame({c: np.zeros(n, dtype=int) for c in models.EARLY_COLUMNS})
    for j in range(60):
        X[f"pick_{j}"] = rng.choice([-1, 0, 1], size=n)
    y = rng.integers(0, 2, size=n)
    m = models.draft_ridge(alphas=(0.01, 10_000.0)).fit(X, y, groups=np.arange(n))
    assert m.best_params_["logit__alpha"] == 10_000.0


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


@needs_real
def test_draft_ridge_beats_early_logit_on_training_games():
    games = data.load_clean(REAL)
    train, _, _ = features.temporal_split(games)
    rows = features.landmark_rows(train, landmarks=(15,))  # one row per game
    X, y, groups = features.model_matrix(train, rows, features.draft_vocabulary(train))
    cv = GroupKFold(5)

    ridge = models.draft_ridge().fit(X, y, groups=groups)
    early = cross_val_predict(
        models.early_logit(), X, y, cv=cv, groups=groups, method="predict_proba"
    )[:, 1]
    early_loss = -np.mean(y * np.log(early) + (1 - y) * np.log(1 - early))
    assert -ridge.best_score_ < early_loss - 0.01


def small_boosting():
    return models.boosting(grid={"max_leaf_nodes": [7], "max_iter": [30, 60]}, n_splits=3)


def landmark_simulation(n_games=4_000, seed=5):
    """Games stacked at the minutes they lasted; first tower decides short games only."""
    rng = np.random.default_rng(seed)
    tower = rng.choice([-1, 1], size=n_games)
    length = rng.uniform(15, 50, size=n_games)
    logit = 3.0 * tower * np.clip(45 - length, 0, None) / 30
    win = (rng.random(n_games) < 1 / (1 + np.exp(-logit))).astype(int)
    rows = pd.concat(
        [
            pd.DataFrame({"game": np.flatnonzero(length >= T), "T": T})
            for T in (15, 25, 35, 45)
        ],
        ignore_index=True,
    )
    game = rows["game"].to_numpy()
    X = pd.DataFrame({c: 0 for c in models.EARLY_COLUMNS}, index=rows.index)
    X["x_firstTower"] = tower[game]
    X["T"] = rows["T"]
    X["pick_1"] = 0
    X["other"] = rng.standard_normal(len(rows))
    return X, win[game], game


def test_boosting_uses_early_objectives_draft_and_minute():
    X, y, game = landmark_simulation()
    m = small_boosting().fit(X, y, groups=game)
    names = m.best_estimator_.named_steps["columns"].get_feature_names_out()
    assert [n.split("__")[1] for n in names] == models.EARLY_COLUMNS + ["pick_1", "T"]
    assert m.best_estimator_.named_steps["trees"].early_stopping is False
    shuffled = X.copy()
    shuffled["other"] = shuffled["other"].sample(frac=1, random_state=1).to_numpy()
    assert np.array_equal(m.predict_proba(X), m.predict_proba(shuffled))


def test_boosting_learns_that_first_tower_fades():
    X, y, game = landmark_simulation()
    m = small_boosting().fit(X, y, groups=game)
    probe = pd.DataFrame({c: 0 for c in models.EARLY_COLUMNS}, index=range(2))
    probe["x_firstTower"] = 1
    probe["T"] = [15, 45]
    probe["pick_1"] = 0
    probe["other"] = 0.0
    early, late = m.predict_proba(probe)[:, 1]
    # Truth: about 0.74 at minute 15, and 0.5 at minute 45.
    assert early - late > 0.15
    assert abs(late - 0.5) < 0.1


def test_boosting_needs_game_ids_and_keeps_games_whole():
    X, y, game = landmark_simulation(n_games=600)
    with pytest.raises(ValueError, match="groups"):
        small_boosting().fit(X, y)
    m = small_boosting().fit(X, y, groups=game)
    for train, held_out in m.cv.split(X, y, game):
        assert not set(game[train]) & set(game[held_out])
