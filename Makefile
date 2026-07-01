PYTHON ?= python3
VENV ?= $(HOME)/.venvs/support-ticket-mlops
IMAGE ?= support-ticket-mlops-api:latest
NAMESPACE ?= support-ticket-mlops
KFP_VERSION ?= 2.16.1
API_PORT ?= 8000
MLFLOW_PORT ?= 5000
MINIO_PORT ?= 9000
MINIO_CONSOLE_PORT ?= 9001
PROMETHEUS_PORT ?= 9090
REDIS_PORT ?= 6379

.PHONY: setup data features train evaluate promote repro test docker-build k8s-deploy k8s-status k8s-port-forward k8s-clean feast-apply feast-materialize prometheus-check kfp-install kfp-compile kfp-ui clean

setup:
	$(PYTHON) -m venv $(VENV)
	. $(VENV)/bin/activate && python -m pip install --upgrade pip
	. $(VENV)/bin/activate && python -m pip install -e ".[dev]"

data:
	$(PYTHON) -m ticket_triage_mlops.data

features:
	$(PYTHON) -m ticket_triage_mlops.features

train:
	$(PYTHON) -m ticket_triage_mlops.train

evaluate:
	$(PYTHON) -m ticket_triage_mlops.evaluate

promote:
	$(PYTHON) -m ticket_triage_mlops.promote_model

repro:
	$(PYTHON) -m dvc repro

test:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy src tests
	$(PYTHON) -m pytest

docker-build:
	docker build -t $(IMAGE) .

k8s-deploy:
	kubectl config use-context orbstack
	kubectl apply -k k8s/base
	kubectl -n $(NAMESPACE) rollout status deployment/postgres --timeout=180s
	kubectl -n $(NAMESPACE) rollout status deployment/minio --timeout=180s
	kubectl -n $(NAMESPACE) rollout status deployment/redis --timeout=180s
	kubectl -n $(NAMESPACE) rollout status deployment/mlflow --timeout=180s
	kubectl -n $(NAMESPACE) rollout status deployment/prometheus --timeout=180s
	kubectl -n $(NAMESPACE) rollout status deployment/api --timeout=180s

k8s-status:
	kubectl -n $(NAMESPACE) get pods,svc,pvc

k8s-port-forward:
	kubectl -n $(NAMESPACE) port-forward svc/api $(API_PORT):80 & \
	kubectl -n $(NAMESPACE) port-forward svc/mlflow $(MLFLOW_PORT):5000 & \
	kubectl -n $(NAMESPACE) port-forward svc/minio $(MINIO_PORT):9000 & \
	kubectl -n $(NAMESPACE) port-forward svc/minio $(MINIO_CONSOLE_PORT):9001 & \
	kubectl -n $(NAMESPACE) port-forward svc/prometheus $(PROMETHEUS_PORT):9090 & \
	kubectl -n $(NAMESPACE) port-forward svc/redis $(REDIS_PORT):6379

k8s-clean:
	kubectl delete -k k8s/base --ignore-not-found

feast-apply:
	cd feature_repo && feast apply

feast-materialize:
	cd feature_repo && feast materialize-incremental "$$(date -u +%Y-%m-%dT%H:%M:%S)"

prometheus-check:
	curl -fsS http://127.0.0.1:$(PROMETHEUS_PORT)/api/v1/targets

kfp-install:
	kubectl config use-context orbstack
	kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$(KFP_VERSION)"
	kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
	kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$(KFP_VERSION)"

kfp-compile:
	$(PYTHON) -m ticket_triage_mlops.kfp_pipeline

kfp-ui:
	kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80

clean:
	rm -rf data/raw/* data/processed/* models/latest/* reports/* mlruns feature_repo/data/*
