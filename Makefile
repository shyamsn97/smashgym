.PHONY: help rollout videos pull deploy bench mapelites smashlab-smoke test lint install clean clean-build clean-pyc clean-test
.DEFAULT_GOAL := help

N ?= 8
STEPS ?= 900
GENS ?= 8
OUT ?= episodes
MODAL ?= .venv/bin/modal

define BROWSER_PYSCRIPT
import os, webbrowser, sys

from urllib.request import pathname2url

webbrowser.open("file://" + pathname2url(os.path.abspath(sys.argv[1])))
endef
export BROWSER_PYSCRIPT

define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-20s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT

BROWSER := python -c "$$BROWSER_PYSCRIPT"

help:
	@python -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

rollout: ## run N gym episodes on Modal and pull events (make rollout N=1)
	$(MODAL) run scripts/deploy_modal.py::main --n $(N) --steps $(STEPS) --save --out $(OUT)

videos: ## full rollout + event stream + mp4s (slow; make videos N=1)
	$(MODAL) run scripts/deploy_modal.py::main --n $(N) --steps $(STEPS) --video --out $(OUT)

pull: ## download existing episode folders from the volume
	$(MODAL) volume get smashgym-data matches $(OUT)

deploy: ## deploy the OpenEnv HTTP/WS server
	$(MODAL) deploy scripts/deploy_modal.py

bench: ## time a SmashEnv reset vs step on Modal
	$(MODAL) run scripts/deploy_modal.py::bench

mapelites: ## LLM MAP-Elites vs CPU (make mapelites GENS=8; DRY=1 skips OpenAI)
	$(MODAL) run scripts/deploy_modal.py::mapelites --gens $(GENS) $(if $(DRY),--dry-run,)

smashlab-smoke: ## one real SmashLab evaluation and frozen submission
	python -m smashgym.lab.cli smoke --smashgym-url "$(SMASHGYM_URL)"

clean: clean-build clean-pyc clean-test ## remove all build, test, coverage and Python artifacts

clean-build: ## remove build artifacts
	rm -fr build/
	rm -fr dist/
	rm -fr .eggs/
	find . -name '*.egg-info' -exec rm -fr {} +
	find . -name '*.egg' -exec rm -f {} +

clean-pyc: ## remove Python file artifacts
	find . -name '*.pyc' -exec rm -f {} +
	find . -name '*.pyo' -exec rm -f {} +
	find . -name '*~' -exec rm -f {} +
	find . -name '__pycache__' -exec rm -fr {} +

clean-test: ## remove test and coverage artifacts
	rm -fr .tox/
	rm -f .coverage
	rm -fr coverage/
	rm -fr .pytest_cache

lint: ## check style with flake8
	isort --profile black smashgym
	black smashgym
	flake8 smashgym

install: clean lint
	python -m pip install . --upgrade

doc:
	rm -r docs/reference/
	pdocs as_markdown smashgym -o docs/reference
	rm docs/reference/smashgym/index.md
	cp examples/*.ipynb docs/examples/
	cp README.md docs/index.md

serve-docs:
	mkdocs serve

commit: install test doc
	git add .
	git commit -a

test:
	python -m pytest --cov=smashgym/ --cov-report html:tests/cov-report tests/

test-html: test
	$(BROWSER) tests/cov-report/index.html
