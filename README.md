# Retail Ranker

[![CI/CD](https://github.com/RemcoHoger/Retail-Ranker/actions/workflows/cicd.yml/badge.svg)](https://github.com/RemcoHoger/Retail-Ranker/actions/workflows/cicd.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Polars](https://img.shields.io/badge/Polars-CD792C?logo=polars&logoColor=white)](https://pola.rs/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dagster](https://img.shields.io/badge/Dagster-4F43DD?logo=dagster&logoColor=white)](https://dagster.io/)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)](https://grafana.com/)

An end-to-end MLOps system for e-commerce candidate product reranking, built on the UCI Online Retail II dataset. It covers Polars data processing, Dagster orchestration, MLflow experiment tracking, PyTorch CPU training and FastAPI serving, Prometheus/Alertmanager/Grafana monitoring, local Kubernetes (`kind`) DTAP deployment, and GitHub Actions CI/CD.

## Problem & Approach

Given a shopper (optional `customer_id`), request context (`country`, `month`), and a list of candidate product stock codes (for example, from a search result or category page), the service (`POST /v1/rank`) orders those candidates by predicted purchase likelihood.

The modeling setup takes inspiration from one of Picnic's engineering blog post, [*The Bitter Lesson, Sweet Results: How We Rebuilt Picnic's Recipe Recommender*](https://jobs.picnic.app/en/blogs/the-bitter-lesson-sweet-results-how-we-rebuilt-picnics-recipe-recommender): framing the task as candidate-pool reranking rather than full-catalog retrieval, replacing hand-crafted customer aggregates with a Deep & Cross Network (DCN) over learned purchase-history embeddings, and benchmarking every iteration against a popularity baseline.

Applying this approach to the UCI Online Retail II dataset (~1.07M multi-sheet Excel transaction rows) introduced several practical constraints that shaped the pipeline:

- **Purchase logs only (no clicks or impressions):** Training uses explicit negative sampling (`4` unbought catalog items per positive purchase; `99` per positive during evaluation) optimized with Binary Cross-Entropy (`BCEWithLogitsLoss`).
- **Noisy invoices & temporal leakage:** Polars cleaning removes cancellations and administrative stock codes. Train/test splitting is strictly chronological (`80/20`) at the invoice level, and customer purchase histories (up to `50` prior items) are constructed strictly point-in-time.
- **Cold-start shoppers (~22% anonymous checkouts), missing context & unseen SKUs:** A country-aware `PopularityRanker` (with a global fallback table) serves anonymous or unseen customers. During training, `10%` contextual dropout masks `country` and `month` so missing request context remains in-distribution, while out-of-vocabulary candidate SKUs receive a deterministic `0.0` score so they do not outrank known catalog items.
- **Model architecture:** `DCNRanker` embeds candidate items, purchase histories (pooled via candidate-conditioned target attention by default, or configurable mean pooling), `country`, and `month`, then passes the concatenated vector through parallel Cross (`2` layers) and Deep MLP (`64 -> 32`) branches.

## System Architecture

Offline, Dagster orchestrates cleaning, leakage-free feature generation, CPU PyTorch training, baseline benchmarking, and MLflow logging before publishing the serving bundle to `models/`. Online, FastAPI loads the immutable bundle once at startup and exposes Prometheus metrics scraped every 5 seconds by Prometheus, Alertmanager, and Grafana.

```mermaid
flowchart LR
    subgraph Offline ["Offline Batch Pipeline (Polars + Dagster + MLflow)"]
        Raw["Online Retail II (.xlsx -> .parquet)"] --> Clean["cleaned_transactions"]
        Clean --> Feat["ranking_features"]
        Feat --> Train["trained_ranker (DCN + Popularity)"]
        Train --> Eval["evaluation_metrics -> MLflow"]
        Eval --> Bundle["models/ Serving Bundle"]
    end

    subgraph Online ["Online Serving & Telemetry (Docker Compose / kind K8s)"]
        Bundle -->|"Read-only mount"| API["FastAPI Serving API (/v1/rank)"]
        API -->|"GET /metrics (5s)"| Prom["Prometheus + Alert Rules"]
        Prom -->|"Firing alerts"| AM["Alertmanager"]
        Prom -->|"PromQL datasource"| Graf["Grafana 6-Panel Dashboard"]
    end
```

## Offline Evaluation

On the chronological holdout split (`models/metrics.json`), each positive test purchase is ranked against `99` sampled catalog negatives (`100`-candidate pools) using tie-aware `HitRate@10`, `NDCG@10`, and test `BCE Loss`. The `evaluation_metrics` asset also enforces an NDCG@10 lift gate against `PopularityRanker`.

| Model | HitRate@10 | NDCG@10 | BCE Loss | Role |
| :--- | :--- | :--- | :--- | :--- |
| **DCNRanker** | **0.4999** (+18.1% rel.) | **0.3154** (+37.6% rel.) | 0.4114 | Personalized ranking for returning customers |
| **PopularityRanker** | 0.4234 | 0.2291 | — | Cold-start & explicit fallback baseline |

## Key MLOps Capabilities

- **DCN with Target Attention & Cold-Start Fallback:** Scores candidate pools per customer context using target-attended purchase histories and automatically falls back to country-aware `PopularityRanker` for anonymous or unseen customers.
- **Shared Offline/Online Code & Validated Serving Bundle:** Shared validation, mapping, and model modules (`src/retail_ranker/`) persist `dcn_model.pt`, `mappings.json`, `popularity.parquet`, `customer_histories.parquet`, and `promotion.json`, loaded once at FastAPI startup with `weights_only=True` and cross-validated index bounds.
- **End-to-End Model Promotion Gate:** Dagster stages candidate checkpoints in `models/.staging/`, benchmarks NDCG@K lift against `PopularityRanker` with an `@asset_check`, and writes `promotion.json`; if DCN underperforms, online `auto` serving automatically demotes to `PopularityRanker` and triggers the `DCNModelDemotedToPopularity` alert.
- **Monitoring & Alerting Stack:** Docker Compose stack running FastAPI, Prometheus, Alertmanager, and a provisioned 6-panel Grafana dashboard, paired with a synthetic traffic generator (`make demo` / `make demo-alerts`) that mirrors Online Retail II distributions and triggers live alerts.
- **Containerized Serving & Kubernetes DTAP:** Multi-stage non-root CPU Docker image (`UID 10001`) and `kind` Kubernetes manifests with Kustomize DTAP overlays (`dev`, `test`, `acc`, `prod`) that trigger automatic `RollingUpdate` rollouts on environment switches.
- **Automated CI/CD & Live Stack Verification:** 3-stage GitHub Actions pipeline running `ruff` and unit/pipeline integration tests (`>= 80%` coverage gate), live Docker container and 4-service Compose verification using synthetic models, and GHCR image publishing on `main` and version tags.

## Key Design Choices

| Component | Choice | Why |
| :--- | :--- | :--- |
| Data Processing | **Polars** | Multi-threaded Rust execution over ~1.07M rows without JVM/cluster overhead |
| Orchestration & Tracking | **Dagster + MLflow** (local) | Lightweight single-process asset lineage with `FilesystemIOManager` checkpointing and nested MLflow experiment runs (vs. multi-container Airflow) |
| Model & Serving | **PyTorch DCN + FastAPI** | Low-latency CPU inference without GPU overhead, strict Pydantic v2 contracts, and automatic cold-start fallback |
| Containerization | **Multi-stage Docker** | Separates dev/training deps (`requirements.txt`) from slim non-root runtime (`requirements-serving.txt`, UID `10001`) |
| Kubernetes & DTAP | **`kind` + Kustomize** | Local Kubernetes setup using `configMapGenerator` hashes so switching `dev`/`test`/`acc`/`prod` triggers automatic `RollingUpdate` rollouts |
| Telemetry | **Prometheus + Alertmanager + Grafana** | Tracks both system health (CPU, RSS vs. limits, HTTP latency) and ML-specific behavior (`HighColdStartFallbackRatio`, score distribution) |
| CI/CD | **GitHub Actions + GHCR** | 3-stage gated pipeline (`lint-and-test` -> `docker-verify` -> `publish-image`) using deterministic synthetic models and Buildx GHA caching to verify the live Docker/Compose stack without downloading the UCI dataset in CI |

## Installation & Requirements

- **OS:** Linux or macOS (WSL2 on Windows)
- **Python:** `3.11+` (`3.11` used in Docker & CI)
- **Containers & K8s:** Docker & Docker Compose (for serving + telemetry stack); `kind` & `kubectl` (for Kubernetes deployment)

```bash
git clone https://github.com/RemcoHoger/Retail-Ranker.git
cd Retail-Ranker

python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

## Quickstart & Live Demo

Follow this two-step workflow: first populate the serving bundle in `models/` (Step 1), then serve it with either Docker Compose + telemetry or local Kubernetes (`kind`) (Step 2). For the fastest end-to-end verification (~2 minutes, no dataset download), run **Option 1A** followed by **Option 2A**; use **Option 1B** for full offline training on UCI Online Retail II.

### Step 1: Prepare the Serving Bundle (`models/`)

#### Option 1A: Fast Synthetic Bundle (No Dataset Download Required)

Generate the four lightweight synthetic serving artifacts in `models/`:

```bash
python -m scripts.generate_synthetic_models
```

#### Option 1B: Full Offline Training Pipeline (UCI Online Retail II + Dagster + MLflow)

Download and convert the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (`make data` creates `data/raw/data.xlsx` and `data/processed/data.parquet` automatically), then materialize the full Dagster pipeline:

```bash
# Download Online Retail II -> data/raw/data.xlsx and convert -> data/processed/data.parquet
make data

# Materialize all 4 Dagster assets (writes models/ and logs nested runs to mlruns/)
dagster asset materialize --select '*' -m infra.dagster

# Optional UIs (Dagster on :3001 avoids colliding with Grafana on :3000)
dagster dev -p 3001
mlflow ui
```

### Step 2: Serve & Run the Live Demo

#### Option 2A: Docker Compose + Observability Stack

Build and start the 4-service stack (`api`, `prometheus`, `alertmanager`, `grafana`) on `:8000` / `:3000` / `:9090` / `:9093`, then stream realistic demo traffic:

```bash
# 1. Build the serving image and start FastAPI + Prometheus + Alertmanager + Grafana
make docker-build
make docker-up

# 2. Open http://localhost:3000/d/retail-ranker-overview and stream 60s of synthetic traffic
make demo

# 3. Trigger HighColdStartFallbackRatio and HighUnknownItemRatio alerts live (check http://localhost:9090/alerts & :9093)
make demo-alerts

# 4. Stop containers when finished
make docker-down
```

#### Option 2B: Local Kubernetes (`kind`) & DTAP Rollouts

Standard Kubernetes manifests live in [infra/k8s/base/](infra/k8s/base/kustomization.yaml) with Kustomize DTAP overlays (`dev`, `test`, `acc`, `prod`). Each overlay uses `configMapGenerator` (`behavior: merge`), producing content-hashed ConfigMaps so environment switches trigger automatic `RollingUpdate` rollouts. `kind` mounts `./models` read-only and exposes FastAPI on port `8001` (without Prometheus/Grafana):

```bash
# Build local image (skip if already built in Option 2A), create kind cluster (retail-ranker), and deploy dev overlay
make docker-build
make k8s-up

# Promote / switch between DTAP overlays (dev, test, acc, prod)
make k8s-deploy K8S_ENV=test
make k8s-deploy K8S_ENV=prod

# Verify live endpoint on port 8001 (optionally stream synthetic traffic to :8001)
curl -s http://localhost:8001/ready
python -m scripts.demo_traffic --api-url http://localhost:8001 --duration 15

# Tear down cluster
make k8s-down
```

| Environment | Replicas | `MAX_CANDIDATES` | `TORCH_NUM_THREADS` | CPU / RAM Limits |
| :--- | :--- | :--- | :--- | :--- |
| `dev` | 1 | `500` | `1` | `1` core / `512Mi` |
| `test` | 1 | `200` | `1` | `1` core / `512Mi` |
| `acc` | 2 | `500` | `2` | `2` cores / `1Gi` |
| `prod` | 2 | `500` | `2` | `2` cores / `1Gi` |

### Sample API Call (`POST /v1/rank`)

Use `http://localhost:8000/v1/rank` for Docker Compose or `http://localhost:8001/v1/rank` for `kind`:

```bash
# Returning customer -> personalized DCN inference (or omit customer_id for Popularity fallback)
curl -s http://localhost:8000/v1/rank \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": 12346,
    "country": "United Kingdom",
    "month": 11,
    "candidate_stock_codes": ["85123A", "22423", "85099B", "21212", "20725"]
  }' | python3 -m json.tool
```

### Localhost Endpoints

| Service | URL | Notes |
| :--- | :--- | :--- |
| FastAPI Swagger UI | `http://localhost:8000/docs` | Interactive API docs (`/health`, `/ready`, `/metrics`, `/v1/rank`) |
| Kubernetes API (`kind`) | `http://localhost:8001/docs` | Mapped to NodePort `30080` so it never collides with Docker Compose `:8000` |
| Grafana Dashboard | `http://localhost:3000/d/retail-ranker-overview` | Provisioned 6-panel serving dashboard (anonymous Admin enabled locally) |
| Prometheus | `http://localhost:9090/alerts` | Scrape targets (`/targets`) and alert rule states (`/alerts`) |
| Alertmanager | `http://localhost:9093` | Active alert grouping and status |
| Dagster UI *(local)* | `http://localhost:3001` | Started via `dagster dev -p 3001` |
| MLflow UI *(local)* | `http://localhost:5000` | Started via `mlflow ui` |

## Testing & Code Quality

```bash
# Run test suite with >= 80% coverage gate (live docker/compose/k8s tests auto-skip if not running)
make test

# Run lint and formatting checks (matches CI)
make lint

# Optionally target live infrastructure suites individually
pytest -v -m docker tests/integration/test_docker_container.py
pytest -v -m live tests/integration/test_monitoring_stack.py
pytest -v -m k8s tests/integration/test_k8s_deployment.py
```

## Project Structure

```text
.
├── .github/workflows/cicd.yml     # GitHub Actions CI/CD (lint, tests, Docker Compose verify, GHCR push)
├── configs/configs.py             # PathsConfig, APIConfig (from_env), and run defaults
├── infra/
│   ├── build/Dockerfile           # Multi-stage non-root CPU serving image
│   ├── docker-compose.yaml        # 4-service stack: api, prometheus, alertmanager, grafana
│   ├── dagster/                   # 4-asset offline training & evaluation pipeline + FilesystemIOManager
│   ├── grafana/                   # Auto-provisioned Prometheus datasource & 6-panel dashboard
│   ├── k8s/                       # kind cluster config, base K8s manifests, and DTAP overlays
│   └── telemetry/                 # Prometheus scrape config, alert_rules.yml, alertmanager.yml
├── scripts/
│   ├── demo_traffic.py            # Synthetic Online Retail II traffic & alert demo generator
│   ├── download_dataset.py        # Download & unpack UCI Online Retail II -> data/raw/data.xlsx
│   ├── generate_synthetic_models.py # Deterministic synthetic serving bundle for CI & smoke tests
│   ├── profile_resources.py       # Offline/online CPU & memory profiler
│   └── xlsx_to_parquet.py         # Multi-sheet Excel -> Parquet ingestion converter
├── src/retail_ranker/             # Core ML package shared across offline training & online serving
│   ├── api/                       # FastAPI app factory, Pydantic v2 schemas, serving bundle & router
│   ├── data.py                    # Polars ingestion & cleaning
│   ├── evaluation.py              # HitRate@K, NDCG@K, and BCE benchmarking
│   ├── features.py                # Chronological split, negative sampling, history encoding
│   ├── models.py                  # DCNRanker (PyTorch) & PopularityRanker
│   ├── training.py                # CPU training loop, artifact persistence, MLflow logging
│   └── validation.py              # Shared schema, bounds, and input validation helpers
├── tests/
│   ├── unit/                      # Fast isolated unit tests across all modules & configs
│   └── integration/               # Pipeline, API, Dagster, Excel, Docker, monitoring, and K8s tests
├── Makefile                       # Common dev, test, Docker, demo, and Kubernetes commands
├── pyproject.toml                 # Package metadata, Dagster entrypoint, pytest markers, coverage config
├── requirements.txt               # Full dev, training, orchestration, and test dependencies
└── requirements-serving.txt       # Minimal pinned CPU runtime dependencies for Docker serving
```

## Limitations & Future Work

This project is scoped to run locally without cloud infrastructure; moving to a production environment would require addressing the following tradeoffs:

- **Item Cold-Start:** Out-of-vocabulary stock codes currently receive a deterministic score of `0.0` (so unknown items do not outrank known catalog products). Future work would add a lightweight text/content-embedding tower over item descriptions to improve zero-shot capabilities.
- **Static Customer History Store:** `CustomerHistoryStore` loads an immutable `customer_histories.parquet` snapshot at startup. In production, this abstraction is designed to swap to an online feature store (e.g., Redis or Feast) updated by streaming checkout events.
- **Artifact Distribution & Scheduled Retraining:** Models are currently mounted from local disk (`./models` / `hostPath`) and triggered manually via Dagster. Production deployment would pull versioned models from S3 / MLflow Model Registry and trigger Dagster retraining on schedules or cold-start/drift alerts.
- **Authentication, TLS & Alert Routing:** Grafana anonymous Admin access and Alertmanager's `"null"` receiver are enabled strictly for zero-config local demos. Production would require OAuth/OIDC, TLS Ingress, and Slack/PagerDuty alert receivers.
- **Autoscaling & In-Cluster Telemetry:** Local `kind` uses fixed DTAP replica counts without `metrics-server`, while Prometheus/Grafana run in Docker Compose. Production Kubernetes would enable Horizontal Pod Autoscaling (HPA) and in-cluster pod scraping.

## Resources

- **Architecture Inspiration:** The candidate-reranking framing and Deep & Cross Network (DCN) modeling approach were inspired by Picnic's engineering blog post, [*The Bitter Lesson, Sweet Results: How We Rebuilt Picnic's Recipe Recommender*](https://jobs.picnic.app/en/blogs/the-bitter-lesson-sweet-results-how-we-rebuilt-picnics-recipe-recommender).
- **Dataset:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
