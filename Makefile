.PHONY: test
test:
	coverage run -m pytest -v -p no:warnings . && coverage report

.PHONY: format
format:
	ruff format . --line-length 120

.PHONY: serve
serve:
	uvicorn retail_ranker.api.app:create_app --factory --host 0.0.0.0 --port 8000

.PHONY: build
docker-build:
	docker build -f infra/build/Dockerfile -t retail-ranker-api:latest .

.PHONY: up
docker-up:
	docker compose -f infra/docker-compose.yaml up -d --wait

.PHONY: down
docker-down:
	docker compose -f infra/docker-compose.yaml down

.PHONY: demo
demo:
	python -m scripts.demo_traffic

.PHONY: demo-alerts
demo-alerts:
	python -m scripts.demo_traffic --trigger-alerts

