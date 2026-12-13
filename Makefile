.PHONY: test
test:
	coverage run -m pytest -v -p no:warnings . && coverage report --fail-under=80

.PHONY: lint
lint:
	ruff check configs/ src/retail_ranker/ infra/dagster/ scripts/ tests/
	ruff format --check --line-length 120 configs/ src/retail_ranker/ infra/dagster/ scripts/ tests/

.PHONY: format
format:
	ruff format . --line-length 120

.PHONY: data
data:
	python -m scripts.download_dataset
	python -m scripts.xlsx_to_parquet

.PHONY: serve
serve:
	uvicorn retail_ranker.api.app:create_app --factory --host 0.0.0.0 --port 8000

.PHONY: docker-build
docker-build:
	docker build -f infra/build/Dockerfile -t retail-ranker-api:latest .

.PHONY: docker-up
docker-up:
	docker compose -f infra/docker-compose.yaml up -d --wait

.PHONY: docker-down
docker-down:
	docker compose -f infra/docker-compose.yaml down

.PHONY: demo
demo:
	python -m scripts.demo_traffic

.PHONY: demo-alerts
demo-alerts:
	python -m scripts.demo_traffic --trigger-alerts

K8S_CLUSTER_NAME ?= retail-ranker
K8S_ENV ?= dev

.PHONY: k8s-up
k8s-up:
	kind get clusters | grep -qx $(K8S_CLUSTER_NAME) || kind create cluster --name $(K8S_CLUSTER_NAME) --config infra/k8s/kind-config.yaml
	$(MAKE) k8s-deploy K8S_ENV=$(K8S_ENV)

.PHONY: k8s-deploy
k8s-deploy:
	docker save retail-ranker-api:latest | kind load image-archive /dev/stdin --name $(K8S_CLUSTER_NAME)
	kubectl apply -k infra/k8s/overlays/$(K8S_ENV)
	kubectl -n retail-ranker rollout status deployment/retail-ranker-api --timeout=120s

.PHONY: k8s-down
k8s-down:
	kind delete cluster --name $(K8S_CLUSTER_NAME)

