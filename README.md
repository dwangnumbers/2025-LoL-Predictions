# 2025-LoL-Predictions

**Which in-game objectives predict wins in ranked League of Legends?**

David Wang · Regression course project, August–December 2025, extended December 2026

## Overview

This project uses logistic regression in R to model whether a team wins a ranked League of Legends game, based on which team secured the game's objectives. It began as a regression course project in Fall 2025. In December 2026 I extended it with a landmark analysis, written up in [`paper/lol_landmark.pdf`](paper/lol_landmark.pdf).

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

## December 2026 extension: landmark analysis

The extension asks how much each early "first" objective is worth, holding the others level, and whether that value changes the longer a game lasts. For each minute T from 15 to 45, it refits a team-relative logistic regression on the games still in progress at T, with a game-level bootstrap for uncertainty.

**Key findings** (49,752 games after removing duplicates and remakes):

- Across all games, first tower is the most valuable early objective: the team that takes it wins with probability 0.660, other early objectives held level, ahead of first dragon at 0.636.
- First tower loses value much faster. The two curves cross at minute 27.0 (bootstrap 95% CI 24.7–29.0). Among games still going at minute 40, first tower is worth almost nothing (0.508) while first dragon still carries an edge (0.553).
- The early-objective model is well calibrated out of sample (5-fold CV AUC 0.787). A draft-only model of picks, bans and summoner spells reaches 0.572.

![Landmark curves](figures/fig1_landmark.png)

### Files

| Folder | Contents |
|---|---|
| `R/` | Analysis scripts, run in order: `01_prepare.R`, `02_models.R`, `04_predict.R`, `05_landmark.R`, `06_figures_tableau.R` (`00_explore.R` and `03_checks.R` are exploratory) |
| `paper/` | Paper (LaTeX source and PDF) |
| `figures/` | Figures used in the paper |
| `data/` | Where `games.csv` goes (not committed) |

### Reproduce

Requires R 4.3 with the `sandwich`, `lmtest`, `glmnet` and `jsonlite` packages. From the repository root:

```bash
mkdir -p out
for s in 01_prepare 02_models 04_predict 05_landmark 06_figures_tableau; do Rscript R/$s.R; done
```

`04_predict.R` takes about 9 minutes and `05_landmark.R` about 5.
