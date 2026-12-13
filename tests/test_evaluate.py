"""Tests for scoring and the game-level bootstrap."""

import numpy as np
import pandas as pd
import pytest

from lolpred import evaluate


def test_scores_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    s = evaluate.scores(y, p)
    assert s["auc"] == pytest.approx(0.75)
    assert s["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert s["log_loss"] == pytest.approx(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def test_weights_equal_repeated_rows():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.2, 0.7, 0.4, 0.6, 0.9])
    w = np.array([2, 0, 1, 3, 1])
    repeated = np.repeat(np.arange(5), w)
    assert evaluate.scores(y, p, w) == pytest.approx(evaluate.scores(y[repeated], p[repeated]))


def test_bootstrap_keeps_games_whole():
    groups = np.array([7, 7, 7, 3, 3, 9])
    for w in evaluate.game_bootstrap_weights(groups, n_boot=50, seed=1):
        assert w[0] == w[1] == w[2]
        assert w[3] == w[4]


def test_bootstrap_draws_as_many_games_as_there_are():
    groups = np.repeat(np.arange(40), 3)
    for w in evaluate.game_bootstrap_weights(groups, n_boot=20, seed=2):
        assert w.reshape(40, 3)[:, 0].sum() == 40


def toy_predictions(n_games=400, seed=0):
    rng = np.random.default_rng(seed)
    game = np.repeat(np.arange(n_games), 2)
    y = np.repeat(rng.integers(0, 2, n_games), 2)
    good = np.clip(0.5 + 0.3 * (2 * y - 1) + rng.normal(0, 0.2, len(y)), 0.01, 0.99)
    coin = np.full(len(y), 0.5)
    return y, {"coin": coin, "good": good}, game


def test_score_table_intervals_cover_estimate_and_compare_models():
    y, preds, game = toy_predictions()
    t = evaluate.score_table(y, preds, game, n_boot=200, reference="coin")
    assert set(t["metric"]) == set(evaluate.METRICS)
    assert ((t["lo"] <= t["estimate"]) & (t["estimate"] <= t["hi"])).all()
    good_auc = t[(t.model == "good") & (t.metric == "auc")].iloc[0]
    assert good_auc.diff_lo > 0.2
    coin_ll = t[(t.model == "coin") & (t.metric == "log_loss")].iloc[0]
    assert coin_ll.estimate == pytest.approx(np.log(2))
    assert coin_ll["diff"] == 0 and coin_ll.diff_lo == 0 and coin_ll.diff_hi == 0


def test_score_table_is_reproducible():
    y, preds, game = toy_predictions(n_games=100)
    a = evaluate.score_table(y, preds, game, n_boot=50, seed=3)
    b = evaluate.score_table(y, preds, game, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_wide_and_markdown_tables():
    y, preds, game = toy_predictions(n_games=100)
    t = evaluate.score_table(y, preds, game, n_boot=50)
    wide = evaluate.wide_table(t)
    assert list(wide.index) == ["coin", "good"]
    assert list(wide.columns) == list(evaluate.METRICS)
    assert wide.loc["coin", "log_loss"].startswith("0.693 (")
    md = evaluate.to_markdown(wide).splitlines()
    assert md[0] == "| Model | AUC | Log loss | Brier |"
    assert len(md) == 4
