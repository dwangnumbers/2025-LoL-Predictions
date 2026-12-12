"""Tests for the team-relative features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolpred import data, features

REAL = Path(__file__).resolve().parents[1] / data.DEFAULT_PATH
needs_real = pytest.mark.skipif(not REAL.exists(), reason="data/games.csv not downloaded")


def toy_draft():
    """Two games with simple drafts."""
    row = {}
    for team, champs in ((1, [1, 2, 3, 4, 5]), (2, [6, 7, 8, 9, 10])):
        for i, c in enumerate(champs, start=1):
            row[f"t{team}_champ{i}id"] = c
            row[f"t{team}_champ{i}_sum1"] = 4  # everyone takes Flash
            row[f"t{team}_champ{i}_sum2"] = 14 if team == 1 else 12
            row[f"t{team}_ban{i}"] = 20 + i
    game2 = dict(row)
    game2["t2_ban1"] = 21  # both teams ban champion 21
    game2["t1_ban5"] = features.NO_BAN
    return pd.DataFrame([row, game2])


def test_team_relative_coding():
    assert list(features.team_relative(np.array([1, 2, 0, 1]))) == [1, -1, 0, 1]


def test_early_objectives_columns_and_values():
    games = pd.DataFrame(
        {"firstBlood": [1, 2], "firstTower": [2, 0], "firstDragon": [0, 1], "firstRiftHerald": [1, 1]}
    )
    x = features.early_objectives(games)
    assert list(x.columns) == [f"x_{v}" for v in features.EARLY_OBJECTIVES]
    assert x.to_dict("list") == {
        "x_firstBlood": [1, -1],
        "x_firstTower": [-1, 0],
        "x_firstDragon": [0, 1],
        "x_firstRiftHerald": [1, 1],
    }


def test_draft_picks_are_signed():
    x = features.draft_features(toy_draft())
    assert x.loc[0, "pick_1"] == 1 and x.loc[0, "pick_6"] == -1
    assert x.filter(like="pick_").sum(axis=1).tolist() == [0, 0]


def test_draft_spells_add_up_over_players():
    x = features.draft_features(toy_draft())
    assert x.loc[0, "spell_4"] == 0      # five Flashes each side cancel
    assert x.loc[0, "spell_14"] == 5     # blue's five Ignites
    assert x.loc[0, "spell_12"] == -5    # red's five Teleports


def test_draft_shared_ban_cancels_and_missing_ban_is_ignored():
    x = features.draft_features(toy_draft())
    assert x.loc[1, "ban_21"] == 0
    assert "ban_-1" not in x.columns
    assert x.loc[1, "ban_25"] == -1


def test_draft_vocabulary_from_training_games_keeps_columns_fixed():
    games = toy_draft()
    vocab = features.draft_vocabulary(games.iloc[[0]])
    later = games.iloc[[1]].copy()
    later["t1_champ1id"] = 999  # a champion not seen in training
    x = features.draft_features(later, vocab)
    assert list(x.columns) == list(features.draft_features(games.iloc[[0]], vocab).columns)
    assert "pick_999" not in x.columns


@needs_real
def test_real_draft_matrix():
    games = data.load_clean(REAL)
    x = features.draft_features(games)
    assert len(x) == len(games)
    assert x.filter(like="pick_").shape[1] == 138
    # every game has five picks per side, so picks sum to zero
    assert (x.filter(like="pick_").sum(axis=1) == 0).all()
    assert (x.filter(like="pick_").abs().sum(axis=1) == 10).all()


def toy_timed():
    return pd.DataFrame(
        {
            "gameId": [10, 11, 12, 13, 14],
            "minutes": [15.0, 30.5, 45.0, 22.9, 50.0],
            "creationTime": [500, 100, 400, 300, 200],
        }
    )


def test_landmark_rows_follow_game_length():
    rows = features.landmark_rows(toy_timed())
    per_game = rows.groupby("gameId")["T"].agg(["min", "max", "count"])
    assert per_game.loc[10].tolist() == [15, 15, 1]
    assert per_game.loc[11].tolist() == [15, 30, 16]
    assert per_game.loc[12].tolist() == [15, 45, 31]
    assert per_game.loc[13].tolist() == [15, 22, 8]
    assert per_game.loc[14].tolist() == [15, 45, 31]  # capped at the last landmark


def test_landmark_rows_point_back_to_their_game():
    games = toy_timed()
    rows = features.landmark_rows(games)
    assert (games["gameId"].to_numpy()[rows["row"]] == rows["gameId"].to_numpy()).all()
    assert (games["minutes"].to_numpy()[rows["row"]] >= rows["T"].to_numpy()).all()


def test_temporal_split_puts_latest_games_in_test():
    train, test, cutoff = features.temporal_split(toy_timed(), test_fraction=0.4)
    assert sorted(test["gameId"]) == [10, 12]
    assert train["creationTime"].max() < cutoff <= test["creationTime"].min()
    assert len(train) + len(test) == 5


def test_temporal_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        features.temporal_split(toy_timed(), test_fraction=1.5)


@needs_real
def test_real_split_and_landmarks():
    games = data.load_clean(REAL)
    train, test, cutoff = features.temporal_split(games)
    assert len(test) == pytest.approx(0.2 * len(games), abs=1)
    assert set(train["gameId"]).isdisjoint(test["gameId"])
    rows = features.landmark_rows(games)
    # every game is in progress at minute 15; counts fall as T grows
    counts = rows.groupby("T").size()
    assert counts.loc[15] == len(games)
    assert counts.is_monotonic_decreasing
    assert counts.loc[40] == (games["minutes"] >= 40).sum()


def toy_full(n=40, seed=0):
    """Random games with every raw column the pipeline reads."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"gameId": np.arange(n), "creationTime": np.arange(n) * 1000})
    g["gameDuration"] = rng.integers(15 * 60, 50 * 60, n)
    g["winner"] = rng.integers(1, 3, n)
    for v in features.EARLY_OBJECTIVES + ["firstBaron", "firstInhibitor"]:
        g[v] = rng.integers(0, 3, n)
    for team in (1, 2):
        for obj in ("tower", "inhibitor", "baron", "dragon", "riftHerald"):
            g[f"t{team}_{obj}Kills"] = rng.integers(0, 10, n)
        champs = rng.choice(np.arange(1, 30), size=(n, 5))
        for i in range(5):
            g[f"t{team}_champ{i + 1}id"] = champs[:, i] + (0 if team == 1 else 100)
            g[f"t{team}_champ{i + 1}_sum1"] = 4
            g[f"t{team}_champ{i + 1}_sum2"] = rng.choice([7, 11, 12, 14])
            g[f"t{team}_ban{i + 1}"] = rng.integers(1, 30, n)
    return data.clean(g)


def test_model_matrix_shapes_and_targets():
    games = toy_full()
    rows = features.landmark_rows(games)
    X, y, groups = features.model_matrix(games, rows)
    assert len(X) == len(y) == len(groups) == len(rows)
    assert (y == games["blue_win"].to_numpy()[rows["row"]]).all()
    assert (X["T"].to_numpy() == rows["T"].to_numpy()).all()


@pytest.mark.parametrize("draft", [True, False])
def test_no_outcome_columns_in_model_matrix(draft):
    """Leakage test: end-of-game information must never be a feature."""
    games = toy_full()
    X, _, _ = features.model_matrix(games, features.landmark_rows(games), draft=draft)
    banned = set(features.OUTCOME_COLUMNS + features.DERIVED_OUTCOME_COLUMNS)
    assert not banned & set(X.columns)
    allowed = ("x_first", "T", "pick_", "ban_", "spell_")
    assert all(c.startswith(allowed) for c in X.columns)
    for leaked in ("Baron", "Inhibitor", "Kills", "winner", "Duration"):
        assert not any(leaked in c for c in X.columns)


def test_model_matrix_ignores_outcome_columns():
    """Leakage test: scrambling every outcome column leaves the features unchanged.

    The landmark rows use game length to decide which games are still going
    at T, which is allowed; the features themselves must not change.
    """
    games = toy_full()
    rows = features.landmark_rows(games)
    vocab = features.draft_vocabulary(games)
    X, _, _ = features.model_matrix(games, rows, vocab)

    scrambled = games.copy()
    rng = np.random.default_rng(1)
    for col in features.OUTCOME_COLUMNS + features.DERIVED_OUTCOME_COLUMNS:
        if col not in ("gameDuration", "minutes"):
            scrambled[col] = rng.permutation(scrambled[col].to_numpy())
    X2, _, _ = features.model_matrix(scrambled, rows, vocab)
    pd.testing.assert_frame_equal(X, X2)


@needs_real
def test_real_model_matrix_is_leak_free():
    games = data.load_clean(REAL)
    train, test, _ = features.temporal_split(games)
    vocab = features.draft_vocabulary(train)
    Xtr, ytr, gtr = features.model_matrix(train, features.landmark_rows(train), vocab)
    Xte, yte, gte = features.model_matrix(test, features.landmark_rows(test), vocab)
    assert list(Xtr.columns) == list(Xte.columns)
    assert set(gtr).isdisjoint(gte)
    banned = set(features.OUTCOME_COLUMNS + features.DERIVED_OUTCOME_COLUMNS)
    assert not banned & set(Xtr.columns)
