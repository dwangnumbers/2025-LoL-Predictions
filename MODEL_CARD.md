# Model card: League of Legends win prediction

David Wang · December 2026 · Code in [`src/lolpred`](src/lolpred) · Background in the paper, [`paper/lol_landmark.pdf`](paper/lol_landmark.pdf)

## What the models do

Each model gives the probability that the blue team wins a ranked League of Legends game. Its inputs are:

- which team took each early first objective;
- the champion draft;
- for the boosting model, the minute the game has reached.

The models were built to study which objectives matter and how their value changes over a game. They are not built to call live games.

| Model | Inputs | How it is fit |
|---|---|---|
| Always blue | none | Training-set blue win rate |
| First tower wins | first tower | Training-set blue win rate for each first-tower outcome |
| Logistic, early objectives | first blood, tower, dragon, Rift Herald | Unpenalized logistic regression, one row per game |
| Ridge logistic, early objectives + draft | the four objectives, 138 champion picks, 138 bans, 9 summoner spells | L2-penalized logistic regression on standardized inputs, penalty 300, one row per game |
| Boosting, early objectives + draft + T | the same inputs plus the minute T | Histogram gradient boosting, 300 rounds, at most 15 leaves, learning rate 0.05, at least 200 rows per leaf, L2 penalty 10; one row per game for each minute from 15 to 45 that the game is still running |

Objectives are coded from blue's side: +1 if blue took it, −1 if red did, 0 if nobody did. Picks, bans and spells are counted the same way, blue's minus red's.

The penalty for the ridge model, and the number of rounds and leaves for the boosting model, were chosen by 5-fold cross-validation on the training games, scored by log loss. All rows from one game stay within the same fold.

## Data

- **Source:** Kaggle, "(LoL) League of Legends Ranked Games" (CC0), 51,490 EUW ranked games from 2017.
- **Cleaning:** 49,752 games are left after removing duplicates and remakes, created between June 8 and September 6, 2017.
- **Training set:** the 39,802 games created before 2017-09-03 01:15 UTC.
- **Test set:** the 9,950 games created after that, through September 6. Each model was scored on it once, after all settings were fixed.

## Results on the test games

95% intervals come from 1,000 bootstrap resamples of test games.

| Model | AUC, minute 15 | Log loss, minute 15 | AUC, every minute | Log loss, every minute |
|---|---|---|---|---|
| Always blue | 0.500 | 0.693 | 0.500 | 0.694 |
| First tower wins | 0.705 | 0.607 | 0.649 | 0.657 |
| Logistic, early objectives | 0.784 (0.775 to 0.792) | 0.561 | 0.718 | 0.627 |
| Ridge logistic, + draft | 0.802 (0.793 to 0.810) | 0.543 | 0.741 | 0.608 |
| Boosting, + draft + T | 0.795 (0.787 to 0.804) | 0.551 | 0.740 | 0.601 (0.592 to 0.609) |

Expected calibration error, over every minute: boosting 0.010, ridge 0.039, logistic 0.053. At minute 15 all three are between 0.010 and 0.018.

The full tables are in [`results/`](results).

## Intended use

- Explaining how much early objectives and the draft say about who wins, and how that changes as a game goes on.
- A worked example of a time-based split, game-level cross-validation and bootstrap intervals.

## Not intended for

- **Betting, or calling games in progress.** The inputs don't include gold, kills or when an objective happened.
- **Judging players or teams.** The data has no player identities, and a win probability says nothing about how well someone played.
- **Current patches or other regions.** Everything was fit on EUW games from 2017.

## Limitations

- **Objective timing is missing.** The dataset records which team took each first objective but not when. A row at minute T can include an objective taken after T, mostly at the early minutes, so those scores may be optimistic.
- **The test set is narrow.** It covers four days, September 3 to 6, 2017, right after the training games. It doesn't show how the models hold up across later patches.
- **The draft features are simple.** Each champion is a separate input, with no features for team composition or champion matchups.
- **The crossover interval is narrow.** The bootstrap interval for the minute-28.2 crossover resamples test games around one fitted model. It leaves out the uncertainty from fitting, which the paper's interval includes.

## Ethical considerations

The data is public and has no player names or account identifiers. The models predict game outcomes only.
