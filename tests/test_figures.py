import pandas as pd

from lolpred import figures


def test_main_draws_both_figures(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    rows = []
    for panel in ("every landmark minute", "minute 15"):
        for model in figures.MODEL_ORDER:
            for b in range(10):
                p = (b + 0.5) / 10
                rows.append({"bin": b, "predicted": p, "observed": p, "n": 100,
                             "model": model, "rows": panel, "ece": 0.0})
    pd.DataFrame(rows).to_csv(results / "calibration.csv", index=False)
    T = list(range(15, 46))
    pd.DataFrame({"T": T,
                  "first_tower_win_prob": [0.65 - 0.004 * (t - 15) for t in T],
                  "first_dragon_win_prob": [0.63 - 0.002 * (t - 15) for t in T]}).to_csv(
        results / "landmark_curves.csv", index=False)
    pd.DataFrame([{"crossover": 25.0, "lo95": 24.0, "hi95": 26.0, "model": "Boosting",
                   "paper": 27.0, "paper_lo95": 24.7, "paper_hi95": 29.0}]).to_csv(
        results / "crossover.csv", index=False)

    out = tmp_path / "figures"
    figures.main(["--results", str(results), "--figures", str(out)])

    for name in ("calibration.png", "landmark_curves.png"):
        assert (out / name).stat().st_size > 10_000
