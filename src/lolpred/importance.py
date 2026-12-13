"""Permutation importance and error analysis on the test games.

Run from the repository root after ``python -m lolpred.run``::

    python -m lolpred.importance

Reads the fitted models and test predictions in ``out/`` and writes
``results/importance.csv`` and ``results/errors.csv``. Nothing is refit.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from lolpred import data, features

MODELS = ["Ridge logistic, early objectives + draft", "Boosting, early objectives + draft + T"]
ERROR_MODELS = ["Logistic, early objectives"] + MODELS


def feature_groups(X):
    """Columns of the model matrix, grouped the way a reader thinks of them."""
    return {
        "First blood": ["x_firstBlood"],
        "First tower": ["x_firstTower"],
        "First dragon": ["x_firstDragon"],
        "First Rift Herald": ["x_firstRiftHerald"],
        "Minute T": ["T"],
        "Champion picks": [c for c in X.columns if c.startswith("pick_")],
        "Bans": [c for c in X.columns if c.startswith("ban_")],
        "Summoner spells": [c for c in X.columns if c.startswith("spell_")],
    }


def permute_group(X, columns, groups, rng):
    """Copy of ``X`` with ``columns`` shuffled between games.

    A game's values move together to another game, to all of that game's
    landmark rows, so a draft stays a real draft and stays the same at
    every minute. The minute ``T`` belongs to the row, not the game, so it
    is shuffled across rows.
    """
    Xp = X.copy()
    if columns == ["T"]:
        Xp["T"] = rng.permutation(X["T"].to_numpy())
        return Xp
    ids, codes = np.unique(np.asarray(groups), return_inverse=True)
    first = X[columns].groupby(codes).first().to_numpy()
    donor = rng.permutation(len(ids))
    Xp[columns] = first[donor[codes]]
    return Xp


def permutation_importance(model, X, y, groups, n_repeats=5, seed=2025):
    """Rise in log loss and drop in AUC when each feature group is shuffled.

    Shuffling removes what the group tells the model and, for models that
    lean on it, also feeds in a wrong value, so a group can cost more when
    shuffled than it adds when the model is refit without it.
    """
    rng = np.random.default_rng(seed)
    p = model.predict_proba(X)[:, 1]
    base_ll, base_auc = log_loss(y, p), roc_auc_score(y, p)
    rows = []
    for name, cols in feature_groups(X).items():
        ll, auc = [], []
        for _ in range(n_repeats):
            q = model.predict_proba(permute_group(X, cols, groups, rng))[:, 1]
            ll.append(log_loss(y, q) - base_ll)
            auc.append(base_auc - roc_auc_score(y, q))
        rows.append({
            "group": name,
            "columns": len(cols),
            "log_loss_increase": np.mean(ll),
            "log_loss_increase_sd": np.std(ll, ddof=1) if n_repeats > 1 else np.nan,
            "auc_drop": np.mean(auc),
        })
    return pd.DataFrame(rows).sort_values("log_loss_increase", ascending=False, ignore_index=True)


def tower_dragon_pattern(games):
    """Who took first tower and first dragon, from blue's point of view."""
    t = features.team_relative(games["firstTower"].to_numpy())
    d = features.team_relative(games["firstDragon"].to_numpy())
    return pd.Series(
        np.select([t * d == 1, t * d == -1], ["Same team took both", "Teams split them"],
                  default="One not taken"),
        index=games.index,
    )


MINUTE_BINS = [14, 24, 34, 45]
MINUTE_LABELS = ["15-24", "25-34", "35-45"]


def error_table(pred, games, models=ERROR_MODELS):
    """Log loss of each model by tower/dragon pattern and landmark minute band."""
    pattern = tower_dragon_pattern(games.set_index("gameId"))
    frame = pred.assign(
        pattern=pattern.loc[pred["gameId"]].to_numpy(),
        minutes=pd.cut(pred["T"], MINUTE_BINS, labels=MINUTE_LABELS),
    )
    rows = []
    for (pat, band), s in frame.groupby(["pattern", "minutes"], observed=True):
        row = {"pattern": pat, "minutes": band, "rows": len(s), "blue_win_rate": s["blue_win"].mean()}
        for m in models:
            row[m] = log_loss(s["blue_win"], s[m], labels=[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=data.DEFAULT_PATH)
    parser.add_argument("--out", default="out")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n-repeats", type=int, default=5)
    args = parser.parse_args(argv)

    out, results = Path(args.out), Path(args.results)
    saved = joblib.load(out / "models.joblib")
    pred = pd.read_csv(out / "test_predictions.csv")
    games = data.load_clean(args.data)
    _, test, _ = features.temporal_split(games)
    rows = features.landmark_rows(test)
    X, y, groups = features.model_matrix(test, rows, saved["vocabulary"])

    imp = pd.concat(
        [permutation_importance(saved["models"][m], X, y, groups, args.n_repeats).assign(model=m)
         for m in MODELS],
        ignore_index=True,
    )
    imp.to_csv(results / "importance.csv", index=False)
    errors = error_table(pred, test)
    errors.to_csv(results / "errors.csv", index=False)
    print(imp.round(4).to_string(index=False))
    print(errors.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
