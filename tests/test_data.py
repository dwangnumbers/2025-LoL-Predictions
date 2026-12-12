"""Tests for loading and cleaning the games data."""

from pathlib import Path

import pandas as pd
import pytest

from lolpred import data

REAL = Path(__file__).resolve().parents[1] / data.DEFAULT_PATH
needs_real = pytest.mark.skipif(not REAL.exists(), reason="data/games.csv not downloaded")


def toy_games():
    """Five rows: a duplicated game, a 3-minute remake and two normal games."""
    base = {c: 0 for c in data.REQUIRED_COLUMNS}
    rows = [
        {**base, "gameId": 1, "gameDuration": 1800, "winner": 1},
        {**base, "gameId": 1, "gameDuration": 1800, "winner": 1},  # exact duplicate
        {**base, "gameId": 2, "gameDuration": 190, "winner": 2},   # remake
        {**base, "gameId": 3, "gameDuration": 900, "winner": 2},   # exactly 15 min, kept
        {**base, "gameId": 4, "gameDuration": 2400, "winner": 2},
    ]
    return pd.DataFrame(rows)


def test_clean_drops_duplicates_and_short_games():
    d = data.clean(toy_games())
    assert list(d["gameId"]) == [1, 3, 4]
    assert d["gameId"].is_unique


def test_clean_codes_blue_win_and_minutes():
    d = data.clean(toy_games())
    assert list(d["blue_win"]) == [1, 0, 0]
    assert list(d["minutes"]) == [30.0, 15.0, 40.0]


def test_clean_does_not_change_its_input():
    raw = toy_games()
    before = raw.copy()
    data.clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_load_raw_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        data.load_raw(tmp_path / "games.csv")


def test_load_raw_reports_missing_columns(tmp_path):
    path = tmp_path / "games.csv"
    toy_games().drop(columns=["firstTower"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="firstTower"):
        data.load_raw(path)


def test_checksum_rejects_other_files(tmp_path):
    path = tmp_path / "games.csv"
    toy_games().to_csv(path, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        data.check_checksum(path)


@needs_real
def test_real_file_checksum_and_rows():
    data.check_checksum(REAL)
    assert len(data.load_raw(REAL)) == data.EXPECTED_ROWS


@needs_real
def test_real_file_duplicates_are_exact_copies():
    raw = data.load_raw(REAL)
    dupes = raw[raw["gameId"].duplicated(keep=False)]
    assert len(dupes) > 0
    assert len(dupes.drop_duplicates()) == dupes["gameId"].nunique()


@needs_real
def test_real_file_matches_paper_counts():
    # paper/lol_landmark.tex, "Cleaning": 437 duplicate rows, 1,301 games under 15 minutes
    raw = data.load_raw(REAL)
    unique = raw.drop_duplicates(subset="gameId")
    assert len(raw) - len(unique) == 437
    assert (unique["gameDuration"] < 15 * 60).sum() == 1_301
    assert round(data.clean(raw)["minutes"].median(), 1) == 30.8


@needs_real
def test_real_file_cleans_to_49752_games():
    d = data.load_clean(REAL)
    assert len(d) == 49_752
    assert d["gameId"].is_unique
    assert d["minutes"].min() >= data.MIN_MINUTES
