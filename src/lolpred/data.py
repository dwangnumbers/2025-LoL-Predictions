"""Loading and cleaning the Kaggle League of Legends ranked games data."""

from pathlib import Path

import pandas as pd

# Default location of the raw file, relative to the repository root.
DEFAULT_PATH = Path("data") / "games.csv"

# Columns the rest of the pipeline depends on. The file has more
# (champion picks, bans and summoner spells), but these must be present.
REQUIRED_COLUMNS = [
    "gameId",
    "creationTime",
    "gameDuration",
    "winner",
    "firstBlood",
    "firstTower",
    "firstInhibitor",
    "firstBaron",
    "firstDragon",
    "firstRiftHerald",
    "t1_towerKills",
    "t2_towerKills",
    "t1_inhibitorKills",
    "t2_inhibitorKills",
    "t1_baronKills",
    "t2_baronKills",
    "t1_dragonKills",
    "t2_dragonKills",
    "t1_riftHeraldKills",
    "t2_riftHeraldKills",
]


def load_raw(path=DEFAULT_PATH):
    """Read the raw games CSV and check that the expected columns are there.

    Parameters
    ----------
    path : str or Path
        Location of games.csv.

    Returns
    -------
    pandas.DataFrame
        One row per game, exactly as stored in the file (no cleaning).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download games.csv from Kaggle "
            "(see data/README.md) and place it in the data/ folder."
        )

    df = pd.read_csv(path)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")

    return df
