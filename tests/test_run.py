"""End-to-end run on random toy games (no real data needed)."""

import numpy as np
import pandas as pd

from lolpred import features, models, run
from test_features import toy_full


def quick_models(monkeypatch):
    monkeypatch.setitem(
        run.MODELS,
        "Ridge logistic, early objectives + draft",
        lambda: models.draft_ridge(alphas=(10.0, 1_000.0), n_splits=3),
    )
    monkeypatch.setitem(
        run.MODELS,
        "Boosting, early objectives + draft + T",
        lambda: models.boosting(grid={"max_leaf_nodes": [7], "max_iter": [10]}, n_splits=3),
    )


def test_fit_on_train_and_predict_test(monkeypatch):
    quick_models(monkeypatch)
    games = toy_full(n=300, seed=4)
    train, test, _ = features.temporal_split(games)
    vocabulary = features.draft_vocabulary(train)
    fitted = run.fit_models(train, vocabulary)
    pred = run.predict(fitted, test, vocabulary)

    assert list(fitted) == list(run.MODELS)
    assert set(pred["gameId"]) == set(test["gameId"])
    assert not set(pred["gameId"]) & set(train["gameId"])
    assert len(pred) == len(features.landmark_rows(test))
    for name in run.MODELS:
        assert pred[name].between(0, 1).all()
    # Models that ignore the minute give a game the same prediction at every T.
    per_game = pred.groupby("gameId")["Logistic, early objectives"].nunique()
    assert (per_game == 1).all()


def test_main_writes_tables(monkeypatch, tmp_path):
    quick_models(monkeypatch)
    games = toy_full(n=300, seed=5)
    monkeypatch.setattr(run.data, "load_clean", lambda path: games)
    run.main(["--out", str(tmp_path / "out"), "--results", str(tmp_path / "results"), "--n-boot", "20"])

    table = pd.read_csv(tmp_path / "results" / "test_scores.csv")
    assert set(table["model"]) == set(run.MODELS)
    assert set(table["rows"]) == {"every landmark minute", "one row per game (minute 15)"}
    ref = table[table["model"] == run.REFERENCE]
    assert np.allclose(ref["diff"], 0)
    md = (tmp_path / "results" / "test_scores.md").read_text()
    assert "| Model | AUC | Log loss | Brier |" in md
    assert (tmp_path / "out" / "models.joblib").exists()
    assert (tmp_path / "out" / "test_predictions.csv").exists()
