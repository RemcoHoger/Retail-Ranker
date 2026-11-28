.PHONY: test
test:
	coverage run -m pytest -v -p no:warnings . && coverage report

.PHONY: format
format:
	ruff format . --line-length 120

.PHONY: serve
serve:
	uvicorn retail_ranker.api.app:create_app --factory --host 0.0.0.0 --port 8000

