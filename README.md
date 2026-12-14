# 2025-LoL-Predictions

**Which in-game objectives predict wins in ranked League of Legends?**

David Wang · Regression course project, August–December 2025, extended December 2026

## Overview

This project uses logistic regression in R to model whether a team wins a ranked League of Legends game, based on which team secured the game's objectives. It began as a regression course project in Fall 2025. In December 2026 I extended it with a landmark analysis, written up in [`paper/lol_landmark.pdf`](paper/lol_landmark.pdf), and with a machine-learning pipeline in Python that tests the same models on held-out games (see [below](#december-2026-machine-learning-pipeline)).

## Data

Kaggle, [“(LoL) League of Legends Ranked Games”](https://www.kaggle.com/datasets/datasnaek/league-of-legends) (CC0): 51,490 ranked games from the EUW server, collected through the Riot Games API in 2017. For each game, the dataset records:

- the game's duration and the winning team;
- which team took the first blood, tower, inhibitor, baron, dragon and Rift Herald;
- each team's total towers, inhibitors, barons, dragons and Rift Heralds;
- each team's champion picks, summoner spells and bans.

Download `games.csv` from the link above into `data/` (see [`data/README.md`](data/README.md)). The raw data is not included in this repository.

## Fall 2025 course project

- **Response:** whether a given team won the game.
- **Model:** logistic regression fit in R.
- **Predictors:** objective-control variables from the dataset.

The project asks how much each early first objective is worth, holding the others level, and whether that value changes the longer a game lasts. For each minute T from 15 to 45, it refits a team-relative logistic regression on the games still in progress at T, with a game-level bootstrap for uncertainty.

**Key findings** (49,752 games after removing duplicates and remakes):

- Across all games, first tower is the most valuable early objective: the team that takes it wins with probability 0.660, other early objectives held level, ahead of first dragon at 0.636.
- First tower loses value much faster. The two curves cross at minute 27.0 (bootstrap 95% CI 24.7–29.0). Among games still going at minute 40, first tower is worth almost nothing (0.508) while first dragon still carries an edge (0.553).
- The early-objective model is well calibrated out of sample (5-fold CV AUC 0.787). A draft-only model of picks, bans and summoner spells reaches 0.572.

![Landmark curves](figures/fig1_landmark.png)

### Reproduce the R analysis

Requires R 4.3 with the `sandwich`, `lmtest`, `glmnet` and `jsonlite` packages. From the repository root:

```bash
mkdir -p out
for s in 01_prepare 02_models 04_predict 05_landmark 06_figures_tableau; do Rscript R/$s.R; done
```

`04_predict.R` takes about 9 minutes and `05_landmark.R` about 5.

## December 2026: machine-learning pipeline

**Question:** do the draft and nonlinear models predict the winner better than the course project's logistic regression, on games they have never seen, and does the minute-27 crossover hold up?

The pipeline is a Python package, [`src/lolpred`](src/lolpred), with tests in [`tests/`](tests). The models are described in the [model card](MODEL_CARD.md).

- **Data:** it uses the same 49,752 games as the R analysis.
- **Split:** games are split by time. Models are fit on the 39,802 games created before 2017-09-03 01:15 UTC and scored once on the 9,950 later games.
- **Settings:** every setting is chosen by cross-validation on the training games, with whole games kept within one fold.

### Models

1. **Always blue:** predicts the training-set blue win rate for every game.
2. **First tower wins:** predicts the training-set win rate of the team that took first tower.
3. **Logistic, early objectives:** the course project's model of first blood, tower, dragon and Rift Herald.
4. **Ridge logistic, early objectives + draft:** adds champion picks, bans and summoner spells, with an L2 penalty.
5. **Boosting, early objectives + draft + T:** gradient-boosted trees fit on one row per game per minute T from 15 to 45 that the game is still running, with T as a feature.

### Findings

Scores on the 9,950 test games, with 95% intervals from 1,000 bootstrap resamples of games. The full table is in [`results/test_scores.md`](results/test_scores.md).

| Model | AUC, minute 15 | AUC, every minute | Log loss, every minute |
|---|---|---|---|
| First tower wins | 0.705 | 0.649 | 0.657 |
| Logistic, early objectives | 0.784 (0.775 to 0.792) | 0.718 | 0.627 |
| Ridge logistic, + draft | **0.802** (0.793 to 0.810) | 0.741 | 0.608 |
| Boosting, + draft + T | 0.795 (0.787 to 0.804) | 0.740 | **0.601** (0.592 to 0.609) |

- **The draft adds real signal.** Adding champion picks, bans and summoner spells raises the minute-15 AUC from 0.784 to 0.802 on the test games.
- **Boosting is best once the game has gone on.** Scored at every minute a game is still running, boosting has the lowest log loss. It is also the best calibrated there: expected calibration error is 0.010, against 0.053 for the logistic model and 0.039 for the ridge model. The two logistic models don't know how long the game has lasted, and their predictions come out too extreme.
- **The crossover holds up.** In the boosting model, first dragon overtakes first tower at minute 28.2. That is inside the paper's 95% interval of 24.7 to 29.0.
- **First tower and first dragon matter most.** Shuffling them across games raises the boosting model's log loss by 0.062 and 0.051. Champion picks come next at 0.019. Bans and summoner spells add almost nothing.
- **Split objectives are close to a coin flip.** When one team took first tower and the other took first dragon, every model's log loss is between 0.65 and 0.70, near the 0.693 of a coin flip.

![Implied win probability of first tower and first dragon by minute](figures/landmark_curves.png)

![Calibration of the three fitted models on the test games](figures/calibration.png)

### How to run

You need Python 3.13 and GNU Make 4.3 or later. Put `games.csv` in `data/` as described above, then run from the repository root:

```bash
make install   # installs the pinned packages in requirements.txt
make all       # runs the tests, fits and scores the models, writes results/ and figures/
```

Fitting and scoring the models takes about 20 minutes, most of it tuning the boosting model. `make all` reruns a step only when its inputs have changed, so running it a second time does not score the test games again. `make test` runs the tests alone; without `games.csv`, the tests that need the real data are skipped. GitHub Actions runs `make test` on every push to `main`.

### Limitations

- **The dataset doesn't record when each first objective was taken.** A row at minute T can include an objective taken after T, mostly at the early minutes, so those scores may be optimistic.
- **The data is old and comes from one server.** All games are EUW ranked games from June to September 2017, and the test games cover only the last four days, September 3 to 6. A test set that recent says little about how the models hold up across later patches.
- **The crossover's interval here is narrow on purpose.** It resamples the test games around one fitted model, so it doesn't include the uncertainty of fitting the model. The paper's interval refits on each resample, so it is wider.
- **The draft model treats each champion separately.** It has no features for team composition or for champion matchups.

## Files

| Path | Contents |
|---|---|
| `R/` | R analysis scripts, run in order: `01_prepare.R`, `02_models.R`, `04_predict.R`, `05_landmark.R`, `06_figures_tableau.R` (`00_explore.R` and `03_checks.R` are exploratory) |
| `src/lolpred/` | Python pipeline: cleaning, features, models, scoring, curves, importance, figures |
| `tests/` | Python tests |
| `results/` | Scores and tables from the Python pipeline |
| `figures/` | Figures used in the paper and in this README |
| `paper/` | Paper (LaTeX source and PDF) |
| `data/` | Where `games.csv` goes (not committed) |
| `Makefile` | `make install`, `make test` and `make all` |
| `MODEL_CARD.md` | What each model is for, how it was fit and scored, and its limits |
