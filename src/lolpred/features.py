"""Team-relative features, from the blue side's point of view.

Every feature is coded so that a positive value favours blue (team 1) and a
negative value favours red (team 2), following R/01_prepare.R and
R/04_predict.R.
"""

import numpy as np
import pandas as pd

# The four early first objectives used in the paper (Model A in R/02_models.R).
EARLY_OBJECTIVES = ["firstBlood", "firstTower", "firstDragon", "firstRiftHerald"]

PICK_COLUMNS = {
    1: [f"t1_champ{i}id" for i in range(1, 6)],
    2: [f"t2_champ{i}id" for i in range(1, 6)],
}
BAN_COLUMNS = {
    1: [f"t1_ban{i}" for i in range(1, 6)],
    2: [f"t2_ban{i}" for i in range(1, 6)],
}
SPELL_COLUMNS = {
    team: [f"t{team}_champ{i}_sum{j}" for i in range(1, 6) for j in (1, 2)]
    for team in (1, 2)
}

# The dataset marks a missing ban with -1.
NO_BAN = -1


def team_relative(first):
    """Recode a first-objective column: +1 blue took it, -1 red, 0 nobody."""
    return np.select([first == 1, first == 2], [1, -1], default=0).astype(int)


def early_objectives(games):
    """Team-relative coding of the four early first objectives.

    Returns a DataFrame with columns ``x_firstBlood``, ``x_firstTower``,
    ``x_firstDragon`` and ``x_firstRiftHerald``, aligned with ``games``.
    """
    return pd.DataFrame(
        {f"x_{v}": team_relative(games[v].to_numpy()) for v in EARLY_OBJECTIVES},
        index=games.index,
    )


def _signed_counts(games, columns, keys, prefix):
    """Count each key on blue's side (+1) and red's side (-1).

    A key that appears on both sides cancels to 0, as in R/04_predict.R.
    Values not in ``keys`` are ignored.
    """
    position = {k: j for j, k in enumerate(keys)}
    out = np.zeros((len(games), len(keys)), dtype=np.int8)
    rows = np.arange(len(games))
    for sign, team in ((1, 1), (-1, 2)):
        for col in columns[team]:
            j = games[col].map(position).to_numpy()
            ok = ~pd.isna(j)
            np.add.at(out, (rows[ok], j[ok].astype(int)), sign)
    return pd.DataFrame(out, index=games.index, columns=[f"{prefix}{k}" for k in keys])


def draft_vocabulary(games):
    """Champion and summoner-spell IDs seen in ``games``.

    Fit this on the training games only, then reuse it for the test games,
    so the columns of the two feature matrices match.
    """
    def ids(columns):
        values = pd.unique(games[columns[1] + columns[2]].to_numpy().ravel())
        return sorted(int(v) for v in values if v != NO_BAN)

    return {
        "picks": ids(PICK_COLUMNS),
        "bans": ids(BAN_COLUMNS),
        "spells": ids(SPELL_COLUMNS),
    }


def draft_features(games, vocabulary=None):
    """Signed counts of champion picks, bans and summoner spells.

    Column ``pick_<id>`` is +1 if blue picked that champion, -1 if red did.
    ``ban_<id>`` and ``spell_<id>`` work the same way (spells can count up
    to +-5). These are known before the game starts.
    """
    if vocabulary is None:
        vocabulary = draft_vocabulary(games)
    return pd.concat(
        [
            _signed_counts(games, PICK_COLUMNS, vocabulary["picks"], "pick_"),
            _signed_counts(games, BAN_COLUMNS, vocabulary["bans"], "ban_"),
            _signed_counts(games, SPELL_COLUMNS, vocabulary["spells"], "spell_"),
        ],
        axis=1,
    )


# Landmark minutes used in the paper (R/05_landmark.R).
LANDMARKS = tuple(range(15, 46))


def landmark_rows(games, landmarks=LANDMARKS):
    """Stack one row per game for every landmark minute it was still going.

    A game of length 30.5 minutes appears at T = 15, 16, ..., 30. The
    model at landmark T then predicts the winner using only games still in
    progress at T, which is how the paper brings time into the model
    without event timestamps.

    Returns
    -------
    pandas.DataFrame
        Columns ``row`` (the game's position in ``games``), ``gameId`` and
        ``T``, sorted by game and then minute.
    """
    minutes = games["minutes"].to_numpy()
    ids = games["gameId"].to_numpy()
    parts = []
    for T in landmarks:
        alive = np.flatnonzero(minutes >= T)
        parts.append(pd.DataFrame({"row": alive, "gameId": ids[alive], "T": T}))
    stacked = pd.concat(parts, ignore_index=True)
    return stacked.sort_values(["row", "T"], kind="stable").reset_index(drop=True)


def temporal_split(games, test_fraction=0.2):
    """Split games by creation time: the latest ``test_fraction`` is the test set.

    Games are ordered by ``creationTime`` and cut at a single moment, so
    every training game was created before every test game. The split is by
    game, so a game's landmark rows never land on both sides.

    Returns
    -------
    train, test : pandas.DataFrame
        Each with a fresh 0..n-1 index.
    cutoff : int
        ``creationTime`` (milliseconds since 1970) of the first test game.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = games.sort_values("creationTime", kind="stable")
    n_test = int(round(test_fraction * len(ordered)))
    cutoff = int(ordered["creationTime"].iloc[len(ordered) - n_test])
    is_test = games["creationTime"] >= cutoff
    train = games[~is_test].reset_index(drop=True)
    test = games[is_test].reset_index(drop=True)
    return train, test, cutoff


# Raw columns that are only known once the game is over, or whose timing is
# unknown (first baron and first inhibitor can happen at any minute). None of
# them may reach a model's feature matrix.
OUTCOME_COLUMNS = [
    "winner",
    "gameDuration",
    "firstBaron",
    "firstInhibitor",
] + [
    f"t{team}_{obj}Kills"
    for team in (1, 2)
    for obj in ("tower", "inhibitor", "baron", "dragon", "riftHerald")
]

# Derived columns that carry the same information.
DERIVED_OUTCOME_COLUMNS = ["blue_win", "minutes"]


def model_matrix(games, rows, vocabulary=None, draft=True):
    """Feature matrix for landmark rows: early objectives, minute T and draft.

    Parameters
    ----------
    games : pandas.DataFrame
        Cleaned games (output of :func:`lolpred.data.clean`).
    rows : pandas.DataFrame
        Output of :func:`landmark_rows` for ``games``.
    vocabulary : dict, optional
        Draft vocabulary fitted on the training games.
    draft : bool
        Include the pick, ban and spell columns.

    Returns
    -------
    X : pandas.DataFrame
        One row per landmark row. Only the early first objectives, ``T`` and
        (optionally) the draft are used.
    y : numpy.ndarray
        1 if blue won.
    groups : numpy.ndarray
        gameId of each row, for splitting by game in cross-validation.
    """
    idx = rows["row"].to_numpy()
    parts = [features_at(games, idx, early_objectives)]
    parts.append(pd.DataFrame({"T": rows["T"].to_numpy()}))
    if draft:
        parts.append(features_at(games, idx, lambda g: draft_features(g, vocabulary)))
    X = pd.concat(parts, axis=1)
    y = games["blue_win"].to_numpy()[idx]
    return X, y, rows["gameId"].to_numpy()


def features_at(games, idx, make):
    """Build per-game features once, then repeat them for each landmark row."""
    per_game = make(games).reset_index(drop=True)
    return per_game.iloc[idx].reset_index(drop=True)
