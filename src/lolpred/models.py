"""Models that predict whether blue wins.

Every model takes the feature matrix from :func:`lolpred.features.model_matrix`
and picks the columns it uses, so all of them can be scored on the same
rows. ``predict_proba(X)[:, 1]`` is the probability that blue wins.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

EARLY_COLUMNS = ["x_firstBlood", "x_firstTower", "x_firstDragon", "x_firstRiftHerald"]


class _RateModel(ClassifierMixin, BaseEstimator):
    """Shared parts of the two baselines: fitted win rates, no features."""

    def _proba(self, p):
        p = np.asarray(p, dtype=float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class AlwaysBlue(_RateModel):
    """Baseline: blue's win rate in the training games, for every game.

    Blue won slightly more often than red in training, so this always picks
    blue. It knows nothing about the game, so its AUC is 0.5.
    """

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return self._proba(np.full(len(X), self.rate_))


class FirstTowerWins(_RateModel):
    """Baseline: the team that took first tower wins.

    To give a probability rather than a hard 0 or 1 (which would make log
    loss infinite), it predicts blue's win rate in the training games with
    the same first-tower outcome: blue took it, red took it, or nobody did.
    """

    column = "x_firstTower"

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        x = np.asarray(X[self.column])
        y = np.asarray(y)
        overall = float(np.mean(y))
        self.rates_ = {
            v: float(np.mean(y[x == v])) if np.any(x == v) else overall
            for v in (-1, 0, 1)
        }
        return self

    def predict_proba(self, X):
        x = np.asarray(X[self.column])
        return self._proba([self.rates_[int(v)] for v in x])


def _select(columns):
    """Keep only ``columns`` of the feature matrix, by name."""
    return ColumnTransformer([("keep", "passthrough", columns)], remainder="drop")


def early_logit():
    """Unpenalized logistic regression on the four early first objectives.

    This is Model A of the Fall 2025 project (R/02_models.R): one
    coefficient per objective plus an intercept for blue's side.
    """
    return Pipeline(
        [
            ("columns", _select(EARLY_COLUMNS)),
            ("logit", LogisticRegression(alpha=0.0, solver="lbfgs")),
        ]
    )


def objective_odds(model):
    """Win probability for taking each early objective, others held level.

    ``expit(beta)`` for each objective, as reported in the paper (0.660 for
    first tower across all games).
    """
    coef = model.named_steps["logit"].coef_[0]
    return dict(zip(EARLY_COLUMNS, 1 / (1 + np.exp(-coef))))
