# Data

Download `games.csv` from Kaggle, ["(LoL) League of Legends Ranked Games"](https://www.kaggle.com/datasets/datasnaek/league-of-legends) (license CC0), and place it in this folder.

Expected file: 51,490 rows, SHA-256 `3197692032ea381c8ff3f64c8eed19706e1478450c7733de8b5738557f63d299`.

The raw data is not committed to the repository.

To check your copy, run `python -m pytest tests/test_data.py` from the repository root. The real-data tests confirm the checksum, the row count and the 49,752 games left after cleaning; they are skipped if the file is missing.
