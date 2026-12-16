# TruthLens. Run `make help`. Uses the project virtualenv if it exists.
PY      := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
BIN     := $(dir $(PY))
TEAM    ?= TeamName

.PHONY: help install lint format type test cov audit security build up down pin-digests \
        api ui docs-check package verify verify-fast verify-stress verify-accuracy

help:
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ -/' || true

install:  ## create .venv and install pinned dependencies (Python 3.12)
	python3.12 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.txt \
	  && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install --no-deps -e .

lint:  ## ruff lint and format check
	$(BIN)ruff check src ui tests scripts && $(BIN)ruff format --check src ui tests scripts

format:  ## auto-format
	$(BIN)ruff format src ui tests scripts && $(BIN)ruff check --fix src ui tests scripts

type:  ## mypy --strict on the core package
	$(BIN)mypy src/truthlens

test:  ## unit, API, job, security and end-to-end tests (synthetic videos only)
	PYTHONPATH=. $(PY) -m pytest tests

cov:  ## tests with coverage on the core package
	PYTHONPATH=. $(PY) -m pytest tests --cov=truthlens --cov-report=term-missing:skip-covered

audit:  ## dependency vulnerability scan
	$(BIN)pip-audit -r requirements.txt --disable-pip

security: audit  ## secrets, SAST, dependencies, images, SBOM (tools that are missing are reported, not skipped silently)
	-@command -v gitleaks >/dev/null && gitleaks detect --no-banner || echo "NOT RUN: gitleaks is not installed"
	$(BIN)bandit -q -r src ui -ll
	-@command -v semgrep >/dev/null && semgrep --config auto --error src || echo "NOT RUN: semgrep is not installed"
	-@command -v trivy >/dev/null && trivy config . && trivy image truthlens-api:local && trivy image truthlens-ui:local || echo "NOT RUN: trivy is not installed"
	-@mkdir -p reports && $(BIN)cyclonedx-py requirements requirements.txt -o reports/sbom.json --of JSON >/dev/null 2>&1 && echo "SBOM written to reports/sbom.json" || echo "NOT RUN: cyclonedx-py"

build:  ## build both images
	docker compose build

up:  ## start the stack (UI on http://127.0.0.1:8501)
	docker compose up -d --wait

down:
	docker compose down

pin-digests:  ## print the digest of the base image so it can be pinned in the Dockerfiles
	docker buildx imagetools inspect python:3.12-slim | grep -m1 Digest

api:  ## run the API locally (needs TRUTHLENS_USER_KEY and TRUTHLENS_ADMIN_KEY)
	$(BIN)uvicorn --factory truthlens.api.main:app_factory --host 127.0.0.1 --port 8000 --no-server-header

ui:  ## run the UI locally
	PYTHONPATH=. $(BIN)streamlit run ui/app.py --server.address=127.0.0.1 --server.port=8501

docs-check:  ## every number in the docs comes from a generated section; no placeholders left
	$(PY) scripts/docs_check.py

package:  ## build $(TEAM).zip and verify it has no videos, .env or secrets
	$(PY) scripts/package.py --team $(TEAM)

verify:  ## every gate (G1-G5, G8, G10-G12); add WITH_DOCS=1 once real results exist
	$(PY) scripts/verify.py $(if $(WITH_DOCS),--with-docs,)

verify-fast:  ## G1, G2, G3, G5
	$(PY) scripts/verify.py --fast

verify-stress:  ## G8: abuse and resource limits
	$(PY) scripts/verify.py --only G8

verify-accuracy:  ## G10: reproducibility (G9 runs on the real data via the evaluate job)
	$(PY) scripts/verify.py --only G10
