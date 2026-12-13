"""Tests for permutation importance and the error table."""

import numpy as np
import pandas as pd
import pytest

from lolpred import importance, models


def landmark_frame(n_games=300, seed=0):
    rng = np.random.default_rng(seed)
    per_game = pd.DataFrame({c: rng.choice([-1, 0, 1], n_games) for c in models.EARLY_COLUMNS})
    per_game["pick_1"] = rng.choice([-1, 1], n_games)
    per_game["pick_2"] = -per_game["pick_1"]
    per_game["ban_3"] = rng.choice([-1, 0, 1], n_games)
    per_game["spell_4"] = rng.integers(-5, 6, n_games)
    rows = pd.DataFrame({"game": np.repeat(np.arange(n_games), 3), "T": np.tile([15, 20, 25], n_games)})
    X = per_game.iloc[rows["game"]].reset_index(drop=True)
    X["T"] = rows["T"].to_numpy()
    logit = 1.2 * X["x_firstTower"] + 0.02 * (X["T"] - 20)
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logit))).to_numpy().astype(int)
    return X, y, rows["game"].to_numpy()


def test_permute_group_moves_whole_games():
    X, _, game = landmark_frame()
    cols = ["pick_1", "pick_2"]
    Xp = importance.permute_group(X, cols, game, np.random.default_rng(1))
    # Every game still has one draft at all of its minutes, and drafts stay valid.
    assert (Xp.groupby(game)[cols].nunique() == 1).all().all()
    assert (Xp["pick_1"] + Xp["pick_2"] == 0).all()
    assert not Xp[cols].equals(X[cols])
    untouched = [c for c in X.columns if c not in cols]
    pd.testing.assert_frame_equal(Xp[untouched], X[untouched])
    assert sorted(Xp["pick_1"]) == sorted(X["pick_1"])


def test_permute_minute_shuffles_rows():
    X, _, game = landmark_frame()
    Xp = importance.permute_group(X, ["T"], game, np.random.default_rng(2))
    assert sorted(Xp["T"]) == sorted(X["T"])
    assert not Xp["T"].equals(X["T"])


def test_permutation_importance_finds_the_feature_that_matters():
    X, y, game = landmark_frame(n_games=2_000)
    m = models.early_logit().fit(X, y)
    imp = importance.permutation_importance(m, X, y, game, n_repeats=3)
    assert imp.iloc[0]["group"] == "First tower"
    assert imp.iloc[0]["log_loss_increase"] > 0.1
    # The early logit ignores the draft and the minute entirely.
    unused = imp[imp["group"].isin(["Champion picks", "Bans", "Summoner spells", "Minute T"])]
    assert np.allclose(unused["log_loss_increase"], 0)


def test_error_table_patterns_and_bands():
    games = pd.DataFrame({
        "gameId": [1, 2, 3],
        "firstTower": [1, 1, 0],
        "firstDragon": [1, 2, 1],
    })
    pred = pd.DataFrame({
        "gameId": [1, 1, 2, 2, 3],
        "T": [15, 30, 15, 40, 15],
        "blue_win": [1, 1, 0, 0, 1],
        "m": [0.8, 0.7, 0.4, 0.3, 0.6],
    })
    t = importance.error_table(pred, games, models=["m"])
    got = {(r.pattern, r.minutes): r.rows for r in t.itertuples()}
    assert got == {
        ("Same team took both", "15-24"): 1,
        ("Same team took both", "25-34"): 1,
        ("Teams split them", "15-24"): 1,
        ("Teams split them", "35-45"): 1,
        ("One not taken", "15-24"): 1,
    }
    row = t[(t.pattern == "Teams split them") & (t.minutes == "35-45")].iloc[0]
    assert row["m"] == pytest.approx(-np.log(0.7))
