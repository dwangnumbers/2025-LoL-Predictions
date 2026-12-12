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
