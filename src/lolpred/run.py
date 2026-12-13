"""Fit every model on the training games and score it once on the test games.

Run from the repository root::

    python -m lolpred.run

Writes ``results/test_scores.csv`` and ``results/test_scores.md``, and keeps
the fitted models and test predictions in ``out/`` (not committed) for the
figures and importance checks.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from lolpred import data, evaluate, features, models

# Name shown in the results table -> how to build the model.
MODELS = {
    "Always blue": models.AlwaysBlue,
    "First tower wins": models.FirstTowerWins,
    "Logistic, early objectives": models.early_logit,
    "Ridge logistic, early objectives + draft": models.draft_ridge,
    "Boosting, early objectives + draft + T": models.boosting,
}
# Fitted on landmark rows (one row per game per minute); the rest on one row per game.
LANDMARK_MODELS = {"Boosting, early objectives + draft + T"}
TUNED = {"Ridge logistic, early objectives + draft", "Boosting, early objectives + draft + T"}
REFERENCE = "Logistic, early objectives"


def fit_models(train, vocabulary, names=None):
    """Fit each model on the training games only."""
    per_game = features.landmark_rows(train, landmarks=(15,))
    stacked = features.landmark_rows(train)
    fitted = {}
    for name in names or MODELS:
        rows = stacked if name in LANDMARK_MODELS else per_game
        X, y, groups = features.model_matrix(train, rows, vocabulary)
        est = MODELS[name]()
        fitted[name] = est.fit(X, y, groups=groups) if name in TUNED else est.fit(X, y)
    return fitted


def predict(fitted, games, vocabulary):
    """Blue's win probability for every landmark row of ``games``."""
    rows = features.landmark_rows(games)
    X, y, groups = features.model_matrix(games, rows, vocabulary)
    out = rows.assign(blue_win=y)
    for name, est in fitted.items():
        out[name] = est.predict_proba(X)[:, 1]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=data.DEFAULT_PATH)
    parser.add_argument("--out", default="out")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    games = data.load_clean(args.data)
    train, test, cutoff = features.temporal_split(games)
    vocabulary = features.draft_vocabulary(train)
    fitted = fit_models(train, vocabulary)

    out, results = Path(args.out), Path(args.results)
    out.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    joblib.dump({"models": fitted, "vocabulary": vocabulary, "cutoff": cutoff}, out / "models.joblib")

    pred = predict(fitted, test, vocabulary)
    pred.to_csv(out / "test_predictions.csv", index=False)

    tables = []
    for label, rows in (
        ("every landmark minute", pred),
        ("one row per game (minute 15)", pred[pred["T"] == 15]),
    ):
        t = evaluate.score_table(
            rows["blue_win"],
            {m: rows[m].to_numpy() for m in MODELS},
            rows["gameId"],
            n_boot=args.n_boot,
            reference=REFERENCE,
        )
        tables.append(t.assign(rows=label))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(results / "test_scores.csv", index=False)

    tuned = {
        name: {k.split("__")[1]: v for k, v in fitted[name].best_params_.items()}
        for name in TUNED
    }
    cut = datetime.fromtimestamp(cutoff / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Scores on the test games",
        "",
        f"Models were fit on the {len(train):,} games created before {cut} and scored once "
        f"on the {len(test):,} games created after it. Brackets are 95% intervals from "
        f"{args.n_boot:,} bootstrap resamples of test games.",
        "",
    ]
    for label, t in table.groupby("rows", sort=False):
        n = (pred if label.startswith("every") else pred[pred["T"] == 15]).shape[0]
        lines += [f"## Scored at {label}: {n:,} rows", "", evaluate.to_markdown(evaluate.wide_table(t)), ""]
    lines += ["Settings chosen by cross-validation on the training games:", "", "```", json.dumps(tuned, indent=2), "```", ""]
    (results / "test_scores.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
