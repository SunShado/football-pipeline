# ⚽ FootballFlow — End-to-End Football ML Pipeline

![CI](https://github.com/YOUR_USERNAME/football-pipeline/actions/workflows/ci.yml/badge.svg)
![CD](https://github.com/YOUR_USERNAME/football-pipeline/actions/workflows/cd.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red)
![MLflow](https://img.shields.io/badge/MLflow-2.10-blue)

A production-grade **end-to-end ML + data engineering pipeline** that ingests live football data, transforms it through a multi-layer warehouse, engineers features with Polars, benchmarks ML models (scikit-learn + PyTorch) via MLflow, serves predictions via a FastAPI REST endpoint, and visualises everything in an interactive Streamlit dashboard — all automated with CI/CD on GitHub Actions, containerised with Docker, and deployable to Azure.

---

## 🏗️ Architecture

```
                         FootballFlow — Full Stack
┌──────────────────────────────────────────────────────────────────────────┐
│                                                                           │
│  ① INGEST            ② STORE           ③ TRANSFORM        ④ ML          │
│  ───────────         ──────────        ────────────        ───────       │
│  football-data.org   DuckDB (local)    dbt staging +       Feature eng.  │
│  REST API       ───▶ Snowflake (cloud) mart models    ───▶ (Polars)      │
│  Python client                                             │             │
│  Pydantic schemas    raw_matches       stg_matches         sklearn       │
│  Retry/throttle      raw_standings     stg_standings       XGBoost   ──▶ │
│                      raw_scorers       agg_team_perf       PyTorch MLP   │
│                      raw_teams                             MLflow        │
│                                                                           │
│  ⑤ SERVE             ⑥ VISUALISE       ⑦ CI/CD            ⑧ DEPLOY      │
│  ────────────        ────────────      ──────────          ──────────    │
│  FastAPI /predict    Streamlit         GitHub Actions      Docker        │
│  Batch endpoint      League table      Lint → Test →       Azure ACI     │
│  Health probe        Match results     dbt compile →       GHCR images   │
│  Pydantic I/O        Top scorers       ML benchmark →      ARM template  │
│                      ML predictions    Deploy                            │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Full Tech Stack

| Job Requirement | Technology | Location |
|---|---|---|
| Python dataframes | Pandas + **Polars** (high-perf) | `ml/features.py` |
| ML workflows | scikit-learn, XGBoost, LightGBM | `ml/experiment.py` |
| Deep learning | **PyTorch** + torchmetrics | `ml/pytorch_model.py` |
| Experiment design | **MLflow** (nested runs, model registry) | `ml/experiment.py` |
| Explainability | **SHAP** + calibration curves | `ml/evaluate.py` |
| Model serving | **FastAPI** + uvicorn | `api/serve.py` |
| Cloud warehouse | **Snowflake** (bulk copy) | `cloud/snowflake_loader.py` |
| Cloud deploy | **Azure** Container Instances | `cloud/azure-deploy.yml` |
| Containerisation | **Docker** + Docker Compose | `Dockerfile`, `docker-compose.yml` |
| CI/CD | **GitHub Actions** | `.github/workflows/` |
| Responsible ML | Model card + parity checks | `model_cards/` |
| Data quality | SQL assertion checks | `transformations/data_quality.py` |
| Orchestration | Prefect | `pipeline.py` |
| Storage | DuckDB (dev) / Snowflake (prod) | `ingestion/load.py` |
| Transformation | dbt-core + dbt-duckdb | `dbt_project/` |
| Dashboard | Streamlit + Plotly | `dashboard/app.py` |
| Testing | pytest (75%+ coverage) | `tests/` |

---

## 📁 Project Structure

```
football-pipeline/
├── .github/workflows/
│   ├── ci.yml              # Lint → Test → ML tests → dbt compile → security scan
│   └── cd.yml              # Pipeline → Train models → Build Docker → Deploy to Azure
│
├── ingestion/              # Data extraction layer
│   ├── extract.py          # API client (retry, rate-limit, Pydantic)
│   ├── load.py             # Idempotent DuckDB loader
│   ├── schemas.py          # Pydantic models (typed contracts)
│   └── settings.py         # Pydantic-settings config
│
├── dbt_project/            # Transformation layer
│   └── models/
│       ├── staging/        # stg_matches, stg_standings
│       └── marts/          # agg_team_performance
│
├── transformations/
│   └── data_quality.py     # 12 SQL assertion checks
│
├── ml/                     # ← Full ML layer
│   ├── features.py         # Feature engineering with Polars
│   ├── experiment.py       # Benchmark 5 models + MLflow + business scoring
│   ├── pytorch_model.py    # Residual MLP in PyTorch with early stopping
│   └── evaluate.py         # SHAP, calibration curves, business impact, parity
│
├── api/                    # ← Model serving
│   └── serve.py            # FastAPI: /predict, /predict/batch, /health
│
├── cloud/                  # ← Cloud deployment
│   ├── snowflake_loader.py # Bulk-load tables to Snowflake
│   └── azure-deploy.yml    # ARM template: Azure Container Instances
│
├── model_cards/            # ← Responsible ML
│   └── match_predictor_card.md
│
├── dashboard/
│   └── app.py              # Streamlit: 5 pages incl. live ML prediction UI
│
├── tests/
│   ├── test_extract.py     # Mocked HTTP tests
│   ├── test_load.py        # DuckDB integration tests
│   ├── test_data_quality.py
│   └── ml/
│       ├── test_features.py # Feature engineering unit tests
│       └── test_api.py      # FastAPI endpoint tests
│
├── pipeline.py             # Prefect orchestration flow
├── Makefile
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/football-pipeline.git
cd football-pipeline
cp .env.example .env       # Add FOOTBALL_API_KEY from football-data.org

pip install -r requirements.txt

make pipeline              # 1. Extract data + dbt transforms + quality checks
make ml-all                # 2. Feature engineering + model benchmark + SHAP
make api                   # 3. Prediction API → http://localhost:8000/docs
make dashboard             # 4. Dashboard      → http://localhost:8501
```

Or with Docker:
```bash
docker-compose up --build  # Dashboard at :8501, API at :8000
```

---

## ⚙️ Makefile Reference

```bash
make pipeline        # Full ELT
make ml-experiment   # sklearn benchmark with MLflow
make ml-pytorch      # Train PyTorch residual MLP
make ml-evaluate     # SHAP + calibration + business impact
make ml-all          # All three ML steps
make api             # Serve predictions (FastAPI, localhost:8000)
make test            # Full pytest suite with coverage
make lint            # ruff + sqlfluff
make dashboard       # Streamlit (localhost:8501)
make docker-up       # Docker Compose
```

---

## 🔄 CI/CD Pipeline

### CI — every push/PR
```
Lint (ruff + sqlfluff)
  └── Unit & integration tests (75%+ coverage gate)
  └── ML feature + API tests (no GPU/real DB needed)
  └── dbt compile check
  └── Security scan (bandit)
```

### CD — merge to main / daily 07:00 UTC cron
```
Run ELT pipeline (fresh API data + dbt)
  └── ML benchmark (sklearn + MLflow)
  └── PyTorch training
  └── SHAP evaluation + figures saved as artifacts
  └── Build & push Docker image to GHCR
  └── Deploy to Azure Container Instances
  └── Open GitHub issue automatically on failure
```

---

## 🤖 ML Details

### Feature Engineering (Polars)
14 features, engineered chronologically (no leakage):
rolling form (pts/GF/GA last 5), head-to-head win rate, days rest, season stage.

### Model Benchmark
5 candidates tracked as nested MLflow runs. Winner chosen by a **business value score**
(0.4 × accuracy + 0.3 × F1-macro + 0.3 × calibration). Typically XGBoost wins on tabular data.

### PyTorch Model
Residual MLP: input projection → residual blocks → classification head.
Class-weighted loss handles draw underrepresentation. Cosine LR + early stopping.

### Prediction API
```
POST /predict          → { predicted_outcome, probabilities, confidence }
POST /predict/batch    → list of above (max 50)
GET  /health           → Kubernetes liveness probe
```

---

## ☁️ Cloud

**Snowflake:** `cloud/snowflake_loader.py` uses `write_pandas` for bulk-loading all raw + prediction tables.

**Azure:** ARM template deploys two containers (API + dashboard) backed by Azure File Share for persistent storage.
```bash
az deployment group create \
  --resource-group football-rg \
  --template-file cloud/azure-deploy.yml \
  --parameters apiKey=$FOOTBALL_API_KEY ...
```

---

## 🧭 Responsible ML

[`model_cards/match_predictor_card.md`](model_cards/match_predictor_card.md) documents:
- Intended uses and hard limits
- Known biases (no injury data, recency bias, distribution shift risk)
- Season-stage performance parity analysis
- Mitigations (class weighting, calibration, temporal splits)
- Retraining criteria

---

## 🌱 Extensions

- [ ] xG (expected goals) features from StatsBomb open data
- [ ] Kafka + Flink for live match event streaming
- [ ] GCP deployment (BigQuery + Vertex AI)
- [ ] Model drift monitoring with Evidently
- [ ] Feature store with Feast

---

## 📝 License
MIT
