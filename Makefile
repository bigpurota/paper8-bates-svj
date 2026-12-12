.DEFAULT_GOAL := all
.NOTPARALLEL:
.DELETE_ON_ERROR:

UV ?= uv
PYTHON ?= .venv/bin/python
RUN_ID ?= replication
RESULTS := results/$(RUN_ID)
ZIP ?= dist/Team12-Paper8.zip
SIM_JOBS ?= 4
VENV_STAMP := .venv/.requirements-stamp
RECORD := $(PYTHON) -m src.run_manifest stage "$(RUN_ID)"
VERIFY := $(PYTHON) -m src.run_manifest verify "$(RUN_ID)"
DERIBIT_ARGS := --start 2024-11-20 --end 2026-12-02 --dvol-end 2026-12-03 --count 10000

.PHONY: all check-upgrades venv data fetch forward-audit tests pricing sims constrained-recovery timeseries run btc-jump-inference btc-returns sensitivity upgrades docs slides verify zip

all: check-upgrades venv data forward-audit tests pricing timeseries sims constrained-recovery run btc-jump-inference btc-returns sensitivity upgrades docs slides verify

venv: $(VENV_STAMP)

$(VENV_STAMP): requirements.txt
	@test -x .venv/bin/python || $(UV) venv --python 3.12 .venv
	.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 required"'
	$(UV) pip sync --strict --python .venv/bin/python requirements.txt
	@touch "$@"

# Offline reproduction uses the archived cache. Fetching is an explicit step.
fetch: venv
	$(PYTHON) -I src/data_deribit.py $(DERIBIT_ARGS) all
	$(PYTHON) -I src/data_deribit.py $(DERIBIT_ARGS) cache
	$(PYTHON) -I src/data_fred.py
	$(PYTHON) -I src/data_dm.py

data: venv
	$(RECORD) data -- $(PYTHON) -I src/check_cache.py
	$(RECORD) audit -- $(PYTHON) -I src/panel.py --config config.yaml --results "$(RESULTS)/data_audit"

forward-audit: venv
	$(RECORD) forward_audit -- $(PYTHON) -m src.forward_audit --config config.yaml --out-dir "$(RESULTS)/forward_audit"

tests: venv
	$(RECORD) tests -- $(PYTHON) -m pytest -q

pricing: venv
	@test -f src/pricing_checks.py || { printf '%s\n' 'Pricing benchmark runner is pending.' >&2; exit 1; }
	$(RECORD) pricing -- $(PYTHON) -m src.pricing_checks --out-dir "$(RESULTS)"

sims: venv
	@test -f src/simulate.py || { printf '%s\n' 'Simulation runner is pending.' >&2; exit 1; }
	$(RECORD) sims -- $(PYTHON) -m src.simulate --config docs/preregistration/config.yaml --out-dir "$(RESULTS)/simulations" --jobs "$(SIM_JOBS)"

constrained-recovery: venv
	$(RECORD) constrained_recovery -- $(PYTHON) -m src.constrained_recovery --config config.yaml --out-dir "$(RESULTS)/constrained_recovery" --jobs "$(SIM_JOBS)"

timeseries: venv
	$(RECORD) timeseries -- $(PYTHON) -m src.returns_test --config config.yaml --out-dir "$(RESULTS)/timeseries"

run: venv
	@test -f src/run_analysis.py || { printf '%s\n' 'BTC empirical analysis runner is pending.' >&2; exit 1; }
	$(RECORD) run -- $(PYTHON) -m src.run_analysis --config config.yaml --out-dir "$(RESULTS)" --jobs "$(SIM_JOBS)"

btc-jump-inference: venv
	$(RECORD) btc_jump_inference -- $(PYTHON) -m src.btc_jump_inference --config config.yaml --analysis-dir "$(RESULTS)" --out-dir "$(RESULTS)/btc_jump_inference" --jobs "$(SIM_JOBS)"

btc-returns: venv
	$(RECORD) btc_returns -- $(PYTHON) -m src.returns_test --config config.yaml --out-dir "$(RESULTS)/btc_returns" --fit-btc --skip-power --dvol data/cache/deribit_dvol.parquet --btc-variance "$(RESULTS)/variance_svjd.csv" --option-params "$(RESULTS)/option_params_svjd.yaml"

sensitivity: venv
	@test -f src/forward_sensitivity.py || { printf '%s\n' 'Forward sensitivity runner is pending.' >&2; exit 1; }
	$(RECORD) sensitivity -- $(PYTHON) -m src.forward_sensitivity --config config.yaml --analysis-dir "$(RESULTS)" --out-dir "$(RESULTS)/forward_sensitivity" --jobs "$(SIM_JOBS)"

check-upgrades:
	@test -f src/upgrades.py || { printf '%s\n' 'The legacy build requires src/upgrades.py, which is absent. See README.md for available targets.' >&2; exit 1; }

upgrades: check-upgrades venv
	$(RECORD) upgrades -- $(PYTHON) -m src.upgrades --config config.yaml --out-dir "$(RESULTS)/upgrades"

docs: venv
	$(RECORD) docs -- $(PYTHON) -m src.build_docs --run-id "$(RUN_ID)"

slides: docs
	@command -v latexmk >/dev/null && command -v xelatex >/dev/null || \
	    { printf '%s\n' 'The slides require TeX Live with latexmk, XeLaTeX and Beamer.' >&2; exit 1; }
	$(PYTHON) -m src.build_docs --run-id "$(RUN_ID)" --check-figures
	$(RECORD) slides -- latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error -outdir=build slides/deck.tex

verify: venv
	$(VERIFY)

zip: venv
	$(PYTHON) -m src.build_zip --run-id "$(RUN_ID)" --output "$(ZIP)"

.PHONY: historical-zip
historical-zip:
	$(PYTHON) -m src.history_package --out "$(ZIP)"
