.PHONY: test
test:
	coverage run -m pytest -v -p no:warnings . && coverage report

.PHONY: format
format:
	ruff format . --line-length 120

