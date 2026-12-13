# Scores on the test games

Models were fit on the 39,802 games created before 2017-09-03 01:15 UTC and scored once on the 9,950 games created after it. Brackets are 95% intervals from 1,000 bootstrap resamples of test games.

## Scored at every landmark minute: 165,684 rows

| Model | AUC | Log loss | Brier |
|---|---|---|---|
| Always blue | 0.500 (0.500 to 0.500) | 0.694 (0.693 to 0.694) | 0.250 (0.250 to 0.250) |
| First tower wins | 0.649 (0.638 to 0.659) | 0.657 (0.648 to 0.666) | 0.232 (0.227 to 0.236) |
| Logistic, early objectives | 0.718 (0.707 to 0.729) | 0.627 (0.616 to 0.638) | 0.217 (0.212 to 0.222) |
| Ridge logistic, early objectives + draft | 0.741 (0.730 to 0.751) | 0.608 (0.597 to 0.619) | 0.208 (0.204 to 0.213) |
| Boosting, early objectives + draft + T | 0.740 (0.730 to 0.751) | 0.601 (0.592 to 0.609) | 0.207 (0.203 to 0.210) |

## Scored at one row per game (minute 15): 9,950 rows

| Model | AUC | Log loss | Brier |
|---|---|---|---|
| Always blue | 0.500 (0.500 to 0.500) | 0.693 (0.693 to 0.694) | 0.250 (0.250 to 0.250) |
| First tower wins | 0.705 (0.697 to 0.714) | 0.607 (0.599 to 0.614) | 0.208 (0.205 to 0.212) |
| Logistic, early objectives | 0.784 (0.775 to 0.792) | 0.561 (0.552 to 0.570) | 0.189 (0.185 to 0.192) |
| Ridge logistic, early objectives + draft | 0.802 (0.793 to 0.810) | 0.543 (0.534 to 0.553) | 0.181 (0.177 to 0.185) |
| Boosting, early objectives + draft + T | 0.795 (0.787 to 0.804) | 0.551 (0.543 to 0.560) | 0.184 (0.181 to 0.188) |

Settings chosen by cross-validation on the training games:

```
{
  "Boosting, early objectives + draft + T": {
    "max_iter": 300,
    "max_leaf_nodes": 15
  },
  "Ridge logistic, early objectives + draft": {
    "alpha": 300.0
  }
}
```
