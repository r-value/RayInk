PY ?= .venv/bin/python

.PHONY: build build-ffi test test-ref lint fmt palette venv clean

build:           ## build the pure-Rust rayink CLI (release)
	cargo build --release -p rayink-cli

build-ffi:       ## build the rayink-ffi shared library for Python reference cross-checks
	cargo build --release -p rayink-ffi

test:            ## run the Rust workspace test suite (release)
	cargo test --workspace --release

test-ref: build-ffi ## run Python reference-vs-Rust, view, and profile tests
	$(PY) -m pytest -v

venv:            ## create .venv and install dev-only Python helpers
	command -v uv >/dev/null && uv venv .venv || python3 -m venv .venv
	command -v uv >/dev/null && uv pip install --python $(PY) -e ".[dev]" || $(PY) -m pip install -e ".[dev]"

lint:            ## check Rust formatting/clippy and Python lint (needs ruff in venv)
	cargo fmt --check
	cargo clippy --workspace --all-targets
	$(PY) -m ruff check python tools tests

fmt:             ## format Rust sources
	cargo fmt

palette: build   ## calibrate and print the default palette
	./target/release/rayink palette

clean:           ## remove build products and caches only - generated images in out/ are kept
	rm -rf target out/cal out/tmp .ruff_cache .pytest_cache
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
