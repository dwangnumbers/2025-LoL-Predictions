"""Scoring on the held-out games, with game-level bootstrap intervals."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

METRICS = ("auc", "log_loss", "brier")


def scores(y, p, weight=None):
    """AUC, log loss and Brier score of win probabilities ``p``."""
    return {
        "auc": roc_auc_score(y, p, sample_weight=weight),
        "log_loss": log_loss(y, p, sample_weight=weight, labels=[0, 1]),
        "brier": brier_score_loss(y, p, sample_weight=weight),
    }


def game_bootstrap_weights(groups, n_boot=1000, seed=2025):
    """Yield one row weight vector per bootstrap resample of games.

    Games are drawn with replacement; a game drawn k times gives all of its
    landmark rows weight k. Resampling games rather than rows keeps the
    rows of one game together, as in R/05_landmark.R.
    """
    rng = np.random.default_rng(seed)
    codes = pd.factorize(np.asarray(groups))[0]
    n_games = codes.max() + 1
    for _ in range(n_boot):
        counts = rng.multinomial(n_games, np.full(n_games, 1 / n_games))
        yield counts[codes]


def score_table(y, predictions, groups, n_boot=1000, seed=2025, reference=None):
    """Point estimates and 95% bootstrap intervals for every model.

    Parameters
    ----------
    y : array
        1 if blue won, one entry per scored row.
    predictions : dict
        Model name -> win probability for blue on the same rows.
    groups : array
        gameId of each row, so resamples draw whole games.
    reference : str, optional
        If given, also report each model's difference from this model,
        computed on the same resamples.

    Returns
    -------
    pandas.DataFrame
        One row per model and metric: ``estimate``, ``lo``, ``hi`` and,
        with ``reference``, ``diff``, ``diff_lo``, ``diff_hi``.
    """
    y = np.asarray(y)
    names = list(predictions)
    point = {m: scores(y, predictions[m]) for m in names}
    draws = {m: {k: [] for k in METRICS} for m in names}
    for w in game_bootstrap_weights(groups, n_boot, seed):
        keep = w > 0
        for m in names:
            s = scores(y[keep], np.asarray(predictions[m])[keep], w[keep])
            for k in METRICS:
                draws[m][k].append(s[k])

    out = []
    for m in names:
        for k in METRICS:
            d = np.array(draws[m][k])
            row = {
                "model": m,
                "metric": k,
                "estimate": point[m][k],
                "lo": np.quantile(d, 0.025),
                "hi": np.quantile(d, 0.975),
            }
            if reference is not None:
                diff = d - np.array(draws[reference][k])
                row.update(
                    diff=point[m][k] - point[reference][k],
                    diff_lo=np.quantile(diff, 0.025),
                    diff_hi=np.quantile(diff, 0.975),
                )
            out.append(row)
    return pd.DataFrame(out)


def wide_table(table, digits=3):
    """One row per model: each metric as ``estimate (lo to hi)``."""
    fmt = f"{{:.{digits}f}}"
    cell = table.apply(
        lambda r: f"{fmt.format(r.estimate)} ({fmt.format(r.lo)} to {fmt.format(r.hi)})",
        axis=1,
    )
    wide = table.assign(cell=cell).pivot(index="model", columns="metric", values="cell")
    order = list(dict.fromkeys(table["model"]))
    return wide.loc[order, list(METRICS)].rename_axis(None, axis=1)


def to_markdown(wide):
    """A plain Markdown table of :func:`wide_table`'s output."""
    header = ["Model", "AUC", "Log loss", "Brier"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model, row in wide.iterrows():
        lines.append("| " + " | ".join([model, *row.tolist()]) + " |")
    return "\n".join(lines)
