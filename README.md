# Support Ticket MLOps

Portfolio-ready local MLOps project for support ticket triage. It demonstrates a
full local workflow with DVC, MLflow, Feast, Kubeflow Pipelines, Prometheus, and
GitHub Actions, running platform services on OrbStack Kubernetes.

The demo model classifies support tickets into `account`, `billing`,
`shipping`, or `technical`.

> Educational project only. The synthetic dataset is intentionally small so the
> full workflow can run locally and in CI.

## Highlights

- Reproducible data, feature, training, evaluation, and promotion stages with DVC
- MLflow tracking and model registry backed by Postgres and MinIO on Kubernetes
- Feast file offline store with Redis online store
- FastAPI inference service with `/predict`, `/health`, and `/metrics`
- Prometheus scraping for API request, latency, prediction, and model metrics
- Kubeflow Pipelines workflow compiled for OrbStack Kubernetes
- GitHub Actions checks for linting, typing, tests, DVC repro, KFP compile, and image build

## Tech Stack

Python, scikit-learn, pandas, MLflow, DVC, Feast, Redis, FastAPI, Prometheus,
Kubeflow Pipelines, Kubernetes, OrbStack, MinIO, Postgres, Ruff, mypy, pytest,
GitHub Actions.

## Architecture

```mermaid
flowchart LR
    RawData["Ticket CSV"] --> DVC["DVC pipeline"]
    DVC --> FeatureBuild["Feature engineering"]
    FeatureBuild --> FeastOffline["Feast file offline store"]
    FeastOffline --> Train["Train classifier"]
    Train --> MLflow["MLflow tracking and registry"]
    MLflow --> MinIO["MinIO artifacts"]
    MLflow --> Postgres["Postgres metadata"]
    FeastOffline --> Redis["Feast Redis online store"]
    Redis --> API["FastAPI prediction service"]
    MLflow --> API
    API --> Prometheus["Prometheus scrape"]
    DVC --> KFP["Kubeflow Pipelines"]
    GitHubActions["GitHub Actions CI"] --> DVC
```

## Quickstart

Create an environment outside the project and install dependencies:

```bash
python3 -m venv ~/.venvs/support-ticket-mlops
source ~/.venvs/support-ticket-mlops/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

Run the local reproducible pipeline:

```bash
make repro
```

Start the API from the local model artifact:

```bash
python3 -m uvicorn ticket_triage_mlops.api:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## OrbStack Kubernetes

Build the API image after running `make repro`, then deploy the local platform:

```bash
make docker-build
make k8s-deploy
```

Port-forward the services:

```bash
make k8s-port-forward
```

Useful local URLs:

- API: `http://127.0.0.1:8000/docs`
- MLflow: `http://127.0.0.1:5000`
- MinIO API: `http://127.0.0.1:9000`
- MinIO Console: `http://127.0.0.1:9001`
- Prometheus: `http://127.0.0.1:9090`

Local MinIO credentials are `minioadmin` / `minioadmin`.

## Pipeline Flow

DVC defines the project workflow in `dvc.yaml`:

- `generate_data`: creates the synthetic ticket dataset and train/test splits
- `build_features`: writes Feast-compatible parquet features
- `train`: trains the text classifier and logs to MLflow
- `evaluate`: computes metrics and enforces the macro-F1 threshold
- `promote_model`: records promotion metadata and sets the MLflow alias when supported

Run only stale stages:

```bash
make repro
```

## Feast

The Feast repository lives in `feature_repo/`. It uses:

- Offline store: local parquet file at `data/processed/ticket_features.parquet`
- Online store: Redis at `REDIS_CONNECTION_STRING`

After Redis is available through Kubernetes and port-forwarding, apply and
materialize features:

```bash
make feast-apply
make feast-materialize
```

## Kubeflow Pipelines

Install standalone KFP on OrbStack Kubernetes:

```bash
make kfp-install
make kfp-ui
```

Compile the pipeline YAML:

```bash
make kfp-compile
```

Upload `kfp/compiled/support_ticket_pipeline.yaml` in the KFP UI. The pipeline
runs the project image, executes `dvc repro`, applies Feast definitions, and
materializes features.

## API Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"subject":"Invoice has a duplicate charge","body":"The latest receipt shows two subscription payments.","priority":"high","customer_tier":"business"}'
```

## Checks

Run local checks:

```bash
make test
```

GitHub Actions runs the same quality gates plus DVC reproduction, KFP
compilation, and Docker image build.

## Cleanup

Delete Kubernetes resources:

```bash
make k8s-clean
```

Remove generated local artifacts:

```bash
make clean
```
