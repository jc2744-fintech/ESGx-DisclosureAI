.PHONY: install dev test lint demo bench bench-quick experiment clean

install:
	pip install -e .

dev:
	pip install -e '.[api,deep,dev]'

test:
	pytest -q

lint:
	ruff check src tests

demo:
	form990-xai real-sample --output-dir artifacts/real_sample

bench:
	form990-xai benchmark --config configs/benchmark.yaml --output-dir benchmarks/results

bench-quick:
	form990-xai benchmark --quick --output-dir artifacts/bench

experiment:
	form990-xai experiment --config configs/experiment_synthetic.yaml

clean:
	rm -rf artifacts runs build dist .pytest_cache .ruff_cache
