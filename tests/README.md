# Merlina Test Suite

Unit, API, hosted/remote contract, and frontend tests for Merlina. All tests run cleanly without a GPU or CUDA installation.

## 🚀 Quick Start

### Install Test Dependencies

```bash
pip install -r tests/requirements-test.txt
# Or with pyproject dev extras:
pip install -e ".[dev]"
```

### Run Python Tests

```bash
# Run the full suite
pytest

# Run with concise output
pytest -q --tb=short

# Run core API tests (matches quick-test.yml)
pytest tests/test_api_comprehensive.py -v

# Run a specific test class or test
pytest tests/test_api_comprehensive.py::TestTrainingEndpoints -v

# Run with coverage
pytest --cov=src --cov=merlina --cov-report=html --cov-report=term
```

### Run Frontend Tests

Requires Node.js 20+:

```bash
node --test tests/frontend/test_*.mjs
```

### Makefile Shortcuts

```bash
make test           # Run pytest suite
make test-cov       # Run with coverage report
make test-parallel  # Run in parallel (pytest -n auto)
make test-api       # Run API test suite
make clean-test     # Clean test/coverage artifacts
```

## 📁 Layout

```
tests/
├── README.md                   # This guide
├── conftest.py                 # Shared pytest configuration & import-time ML mocks
├── requirements-test.txt       # Test-only dependencies
├── test_api_comprehensive.py   # Core FastAPI endpoint suite
├── test_*.py                   # Feature, dataset, GPU, queue, remote, VLM, diffusion, storage tests
├── hosted/                     # Wishcraft hosted control-plane tests
├── frontend/                   # Node.js unit tests & Playwright browser specs
└── fixtures/                   # Sample test datasets
```

## Running Without a GPU

`conftest.py` and test fixtures mock heavy GPU/ML dependencies (`torch`, `transformers`, `peft`, etc.) when needed so the suite runs on CPU-only laptops and GitHub Actions runners.

## 🔗 More Information

- **Project & Architecture Guide**: [../CLAUDE.md](../CLAUDE.md)
- **CI Workflows**: [../.github/workflows/README.md](../.github/workflows/README.md)
- **API Reference**: [../API.md](../API.md) (or `http://localhost:8000/docs` while running)
