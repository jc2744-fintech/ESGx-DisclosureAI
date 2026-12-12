# Contributing

Thanks for helping make Form 990 review prioritization more transparent.

1. `make dev` installs the package with API, deep-learning and developer extras.
2. Keep every new score explainable: if a component emits a number, it must emit the
   reasons for that number, and the interpretation caveat must travel with it.
3. Add tests with **synthetic or public data only** — never commit private filings,
   entity salts, reviewer notes or model artifacts trained on non-public data.
4. Run `make lint test` before opening a pull request. Benchmark-affecting changes should
   include a fresh `make bench` run and the updated `benchmarks/results/`.
5. New XML fields: add aliases to `FIELD_ALIASES`, extend a fixture, and assert the value in
   `tests/test_xml_parser.py`.
6. New labeling functions need a description, threshold, declared confidence, explanation
   family and a test; document them in `docs/METHODOLOGY.md`.
