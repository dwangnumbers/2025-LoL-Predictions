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
