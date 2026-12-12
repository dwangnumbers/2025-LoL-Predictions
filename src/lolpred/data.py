"""Loading and cleaning the Kaggle League of Legends ranked games data."""

import hashlib
from pathlib import Path

import pandas as pd

# Default location of the raw file, relative to the repository root.
DEFAULT_PATH = Path("data") / "games.csv"

# Fingerprint of the Kaggle file the analysis was built on (see data/README.md).
EXPECTED_SHA256 = "3197692032ea381c8ff3f64c8eed19706e1478450c7733de8b5738557f63d299"
EXPECTED_ROWS = 51_490

# Games shorter than this are remakes or early surrenders, not played-out games.
MIN_MINUTES = 15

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


def file_sha256(path):
    """SHA-256 hex digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checksum(path=DEFAULT_PATH):
    """Raise ValueError unless the file is the exact Kaggle games.csv."""
    digest = file_sha256(path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {EXPECTED_SHA256}. "
            "It is not the Kaggle file the analysis was built on."
        )
    return digest


def clean(raw):
    """Remove duplicate games and games under 15 minutes.

    Follows R/01_prepare.R:

    1. Rows that repeat a gameId are exact copies; keep the first.
    2. Drop games shorter than 15 minutes (remakes and early surrenders).
    3. Add ``minutes`` (game length) and ``blue_win`` (1 if team 1, the
       blue side, won).

    Parameters
    ----------
    raw : pandas.DataFrame
        Output of :func:`load_raw`.

    Returns
    -------
    pandas.DataFrame
        One row per played-out game, with a fresh 0..n-1 index.
    """
    d = raw.drop_duplicates(subset="gameId", keep="first")
    d = d.assign(minutes=d["gameDuration"] / 60)
    d = d[d["minutes"] >= MIN_MINUTES]
    d = d.assign(blue_win=(d["winner"] == 1).astype(int))
    return d.reset_index(drop=True)


def load_clean(path=DEFAULT_PATH, verify=True):
    """Load games.csv, optionally check its checksum, and clean it."""
    if verify:
        check_checksum(path)
    return clean(load_raw(path))
