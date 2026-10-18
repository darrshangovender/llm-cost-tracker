.PHONY: install test lint demo bench clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/

lint:
	ruff check .

# Offline: synthetic traffic through a fake client, then reports.
demo:
	python examples/offline_demo.py

bench:
	python benchmarks/overhead.py

clean:
	rm -rf .pytest_cache .ruff_cache *.egg-info demo_calls.db*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
