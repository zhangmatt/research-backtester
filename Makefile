.PHONY: test metrics

test:
	python3 -m pytest -q

metrics:
	python3 scripts/run_metrics.py

