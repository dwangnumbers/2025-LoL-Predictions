# Python pipeline. `make all` runs the tests, then fits, scores, analyses and draws.
# Each step runs only when its outputs are missing or older than its inputs,
# so a second `make all` does not score the test games again.

PYTHON ?= python
DATA   ?= data/games.csv
RUN    = PYTHONPATH=src $(PYTHON) -m

MODELS     = out/models.joblib out/test_predictions.csv
SCORES     = results/test_scores.csv results/test_scores.md
CURVES     = results/calibration.csv results/auc_by_minute.csv results/landmark_curves.csv results/crossover.csv
IMPORTANCE = results/importance.csv results/errors.csv
FIGURES    = figures/calibration.png figures/landmark_curves.png

.PHONY: all test install clean

all: test $(IMPORTANCE) $(FIGURES)

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

# Fits every model on the training games and scores each once on the test games.
$(MODELS) $(SCORES) &: $(DATA)
	mkdir -p out results
	$(RUN) lolpred.run --data $(DATA)

$(CURVES) &: $(MODELS)
	$(RUN) lolpred.curves --data $(DATA)

$(IMPORTANCE) &: $(MODELS)
	$(RUN) lolpred.importance --data $(DATA)

$(FIGURES) &: $(CURVES)
	$(RUN) lolpred.figures

# Removes the saved models and test predictions only; results/ and figures/ are committed.
clean:
	rm -rf out
