# 2025-LoL-Predictions

**Which in-game objectives predict wins in ranked League of Legends?**

David Wang · Regression course project, August–December 2025

## Overview

This project uses logistic regression in R to model whether a team wins a ranked League of Legends game, based on which team secured the game's objectives.

## Data

Kaggle, [“(LoL) League of Legends Ranked Games”](https://www.kaggle.com/datasets/datasnaek/league-of-legends) (CC0): 51,490 ranked games from the EUW server, collected through the Riot Games API in 2017. For each game, the dataset records:

- the game's duration and the winning team;
- which team took the first blood, tower, inhibitor, baron, dragon and Rift Herald;
- each team's total towers, inhibitors, barons, dragons and Rift Heralds;
- each team's champion picks, summoner spells and bans.

Download `games.csv` from the link above into a `data/` folder. The raw data is not included in this repository.

## Method

- **Response:** whether a given team won the game.
- **Model:** logistic regression fit in R.
- **Predictors:** objective-control variables from the dataset.
