# FootballFlow Makefile
# ─────────────────────────────────────────────────────────────
# Usage: make <target>
# ─────────────────────────────────────────────────────────────

.PHONY: help install pipeline extract transform quality test lint \
        dashboard docker-up docker-down docker-pipeline clean

# ── Help ─────────────────────────────────────────────────────
help:
	@echo ""
	@echo "⚽  FootballFlow — Available Commands"
	@echo "────────────────────────────────────────"
	@echo "  make install        Install all Python dependencies"
	@echo "  make pipeline       Run full ELT pipeline (extract + load + transform)"
	@echo "  make extract        Extract data from API only"
	@echo "  make transform      Run dbt transformations only"
	@echo "  make quality        Run data quality checks"
	@echo "  make test           Run all tests with coverage"
	@echo "  make lint           Run ruff + sqlfluff linters"
	@echo "  make dashboard      Launch Streamlit dashboard"
	@echo "  make docker-up      Start Docker services (dashboard)"
	@echo "  make docker-down    Stop Docker services"
	@echo "  make docker-pipeline Run pipeline in Docker"
	@echo "  make clean          Remove generated data files"
	@echo ""

# ── Setup ────────────────────────────────────────────────────
install:
	pip install -r requirements.txt
	mkdir -p data/processed data/raw

# ── Pipeline ─────────────────────────────────────────────────
pipeline: extract transform quality
	@echo "✅ Full pipeline complete"

extract:
	@echo "📡 Extracting data from API..."
	python pipeline.py

transform:
	@echo "🔄 Running dbt transformations..."
	cd dbt_project && dbt deps && dbt run --profiles-dir .

quality:
	@echo "🔍 Running data quality checks..."
	python -c "\
from ingestion.settings import Settings; \
from transformations.data_quality import run_quality_checks; \
results = run_quality_checks(Settings()); \
passed = sum(1 for r in results.values() if r['passed']); \
print(f'Quality: {passed}/{len(results)} checks passed')"

# ── ML ───────────────────────────────────────────────────────
ml-experiment:
	@echo "🧪 Running ML experiment benchmark..."
	mkdir -p models reports/figures mlruns
	python -m ml.experiment

ml-evaluate:
	@echo "📊 Running model evaluation + SHAP..."
	python -m ml.evaluate

ml-pytorch:
	@echo "🔥 Training PyTorch model..."
	python -m ml.pytorch_model

ml-all: ml-experiment ml-pytorch ml-evaluate
	@echo "✅ All ML workflows complete"

# ── API ──────────────────────────────────────────────────────
api:
	@echo "🚀 Starting prediction API at http://localhost:8000"
	uvicorn api.serve:app --reload --port 8000

api-docker:
	docker-compose up --build prediction-api

# ── Testing ──────────────────────────────────────────────────
test:
	@echo "🧪 Running tests..."
	pytest tests/ \
		--cov=ingestion \
		--cov=transformations \
		--cov=ml \
		--cov=api \
		--cov-report=term-missing \
		--cov-fail-under=75 \
		-v

test-fast:
	pytest tests/ -x -q

# ── Linting ──────────────────────────────────────────────────
lint:
	@echo "🔎 Running linters..."
	ruff check . --fix
	ruff format .
	sqlfluff lint dbt_project/models/ --dialect duckdb || true

# ── Dashboard ────────────────────────────────────────────────
dashboard:
	@echo "📊 Launching dashboard at http://localhost:8501"
	streamlit run dashboard/app.py

# ── Docker ───────────────────────────────────────────────────
docker-up:
	docker-compose up --build -d dashboard
	@echo "✅ Dashboard at http://localhost:8501"

docker-down:
	docker-compose down

docker-pipeline:
	docker-compose --profile pipeline run --rm pipeline

# ── Cleanup ──────────────────────────────────────────────────
clean:
	@echo "🧹 Cleaning generated files..."
	rm -rf data/processed/*.duckdb
	rm -rf data/raw/*.json
	rm -rf .pytest_cache
	rm -rf coverage.xml htmlcov
	rm -rf dbt_project/target dbt_project/dbt_packages
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "Done."
