"""Models that predict whether blue wins.

Every model takes the feature matrix from :func:`lolpred.features.model_matrix`
and picks the columns it uses, so all of them can be scored on the same
rows. ``predict_proba(X)[:, 1]`` is the probability that blue wins.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EARLY_COLUMNS = ["x_firstBlood", "x_firstTower", "x_firstDragon", "x_firstRiftHerald"]
DRAFT_PREFIXES = ("pick_", "ban_", "spell_")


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
    """Keep only ``columns`` of the feature matrix, by name.

    ``columns`` is a list of names or a callable that picks names from the
    fitted matrix's columns.
    """
    return ColumnTransformer([("keep", "passthrough", columns)], remainder="drop")


def _early_and_draft(X):
    return EARLY_COLUMNS + [c for c in X.columns if c.startswith(DRAFT_PREFIXES)]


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


# Penalty strengths tried for the draft model. In scikit-learn's scaling the
# penalty is 0.5 * alpha * ||w||^2 against the summed log loss, so alpha is in
# units of games.
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 300.0, 1_000.0, 3_000.0, 10_000.0)


def draft_ridge(alphas=RIDGE_ALPHAS, n_splits=5):
    """Ridge (L2) logistic regression on the early objectives and the draft.

    The draft adds about 285 pick, ban and spell columns, so the
    coefficients are shrunk, as with ``cv.glmnet(alpha = 0)`` in
    R/04_predict.R. Columns are standardized first, as glmnet does.

    The penalty is chosen by cross-validated log loss on the data passed to
    ``fit``, split by game, so landmark rows of one game never sit on both
    sides. Pass the game ids as ``groups``::

        model = draft_ridge().fit(X_train, y_train, groups=game_ids)

    Fit it on the training games only; the test games are never seen.
    """
    pipe = Pipeline(
        [
            ("columns", _select(_early_and_draft)),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(solver="lbfgs", max_iter=1_000)),
        ]
    )
    return GridSearchCV(
        pipe,
        {"logit__alpha": list(alphas)},
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=n_splits),
    )


# Settings tried for the boosting model. Learning rate, L2 penalty and leaf
# size are fixed from a first look at the training data; the tree size and
# the number of rounds are tuned.
BOOSTING_GRID = {
    "max_leaf_nodes": [15, 31],
    "max_iter": [100, 200, 300],
}


def boosting(grid=None, n_splits=5, random_state=0):
    """Gradient-boosted trees on landmark rows: early objectives, T and draft.

    Each game appears once for every landmark minute it lasted, with the
    minute ``T`` as a feature, so the trees can learn that an objective is
    worth less in long games.

    scikit-learn's built-in early stopping is turned off: it holds out a
    random 10% of *rows*, so landmark rows of one game land on both sides
    and the trees keep fitting individual games. The number of rounds is
    tuned instead, with the other settings, by cross-validated log loss
    with folds split by game. Pass the game ids as ``groups``::

        model = boosting().fit(X_train, y_train, groups=game_ids)

    Fit it on the training games only; the test games are never seen.
    """
    trees = HistGradientBoostingClassifier(
        learning_rate=0.05,
        l2_regularization=10.0,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=random_state,
    )
    pipe = Pipeline([("columns", _select(_boosting_columns)), ("trees", trees)])
    grid = BOOSTING_GRID if grid is None else grid
    return GridSearchCV(
        pipe,
        {f"trees__{k}": list(v) for k, v in grid.items()},
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=n_splits),
    )


def _boosting_columns(X):
    return _early_and_draft(X) + ["T"]
