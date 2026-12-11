# Shortcuts for the commands documented in docs/reproducing.md. Run `make help` for the list.
PYTHON ?= python3.12
PY := .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help setup test test-py test-ts lint lint-py typecheck build fixtures diagrams report verify models competitive-models exact-values guide-data compute-cost results

help:           ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+):.*## (.*)/  make \1\t\2/'

setup:          ## install the Node and Python dependencies
	npm ci
	$(PYTHON) -m venv .venv && $(PY) -m pip install -r training/requirements.txt

test: test-py test-ts   ## run both test suites

test-py:        ## Python tests (training, evaluation, analysis, native core)
	$(PY) -m pytest training/tests -q

test-ts:        ## TypeScript tests (game engine, computer players, UI)
	npm test

lint:           ## oxlint
	npm run lint

lint-py:        ## ruff (critical Python checks)
	ruff check training ops scripts report/scripts

typecheck:      ## TypeScript type check
	npm run typecheck

build:          ## type-check and build the game into dist/
	npm run build

fixtures:       ## regenerate the cross-language fixtures
	npm run fixtures
	$(PY) scripts/generate_alphabeta_fixtures.py

DIAGRAMS := board solver learners ladder training teacher lesson

diagrams:       ## build the report's TikZ diagrams (report/diagrams/*.pdf)
	cd report/diagrams && for name in $(DIAGRAMS); do pdflatex -interaction=nonstopmode -halt-on-error $$name.tex >/dev/null || exit 1; done

report:         ## regenerate the report's figures and numbers from the tracked results, then build report/report.pdf
	$(PY) report/scripts/report_figures.py
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

verify:         ## recompute the settings comparison and every number of the report from results/ and diff against the tracked files
	$(PY) -m ops.candidate_intervals >/dev/null
	$(PY) report/scripts/report_figures.py >/dev/null
	git diff --exit-code -- results/exact-guided/candidates.json report/generated 'report/figs/*.csv'

models:         ## export the exact-guided arm's representative agents (after the goats' and tigers' extra lessons) and the opponent registry to public/models/ (needs runs/)
	$(PY) -m training.export --arm exact-guided --goat-lessons results/exact-guided/goat-lesson2.json --tiger-lessons results/exact-guided/tiger-lesson1.json --runs runs --results results --out public/models
	$(MAKE) guide-data

competitive-models: ## export the solver-free competitive arm instead of the exact-guided one (needs runs/)
	$(PY) -m training.export --arm competitive --runs runs --results results --out public/models
	$(MAKE) guide-data

exact-values:   ## refit the exact score's placement values from the tracked positions into results/exact-values
	$(PY) -m training.exact_values fit --positions results/exact-values/positions.npz --out results/exact-values --workers 8 --epochs 12

guide-data:     ## recompute the Documentation page's numbers from the training code and the published models
	$(PY) -m training.guide_data

compute-cost:   ## training, per-decision and play-time cost of every algorithm and role, with strength, into results/compute/cost.json (needs runs/)
	$(PY) -m training.analysis.compute_cost --arms competitive exact-guided

results:        ## copy the compact outputs of both arms from runs/ into results/
	$(PY) -m ops.collect_results --runs runs --out results
