# GitHub Actions Workflows

This directory contains the CI/CD workflows for Merlina.

## Workflows

### 1. Tests (`tests.yml`)
- **Triggers**: Push and pull requests targeting `main`, `master`, or `develop`
- **Matrix**: Python 3.11 and 3.12
- **What it does**: Runs the pytest suite (without requiring a GPU or PyTorch), generates coverage reports (uploaded to Codecov on Python 3.12), and runs lint checks.

### 2. Quick Tests (`quick-test.yml`)
- **Triggers**: Push to any branch
- **Runtime**: Python 3.12 (5-minute timeout)
- **What it does**: Fast fail-fast run of `tests/test_api_comprehensive.py` on every push.

### 3. Frontend Tests (`frontend-tests.yml`)
- **Triggers**: Push and pull requests touching `frontend/`, `tests/frontend/`, or the workflow file
- **Runtime**: Node.js 22 (and Python 3.12 for parity checks)
- **What it does**: Runs `node --test tests/frontend/test_*.mjs` unit tests and frontend checks.

### 4. Wishcraft Pilot Checks (`wishcraft.yml`)
- **Triggers**: Pull requests and pushes to `main` or `feat/m3-*`
- **Matrix**: Python 3.11 and 3.12 + Node.js 22 / Playwright Chromium
- **What it does**: Runs storage, remote lifecycle, hosted identity/billing/advisor contract tests, plus hosted studio frontend tests.

### 5. Docker Image (`docker.yml`)
- **Triggers**: Push to `main`, `v*` tags, PRs touching Docker/worker files, or manual dispatch
- **What it does**: Builds `ghcr.io/schneewolf-labs/merlina` (`Dockerfile`) and `ghcr.io/schneewolf-labs/merlina-serve` (`Dockerfile.serve`). Pushes to GHCR on `main` (`latest`) and `v*` tags (`X.Y.Z` + `latest`); PRs run build-only checks.

### 6. Publish to PyPI (`publish.yml`)
- **Triggers**: Published GitHub releases (or manual dispatch for dry-run build + smoke test)
- **Runtime**: Python 3.12
- **What it does**: Builds sdist/wheel, smoke-tests the wheel in a clean venv (`merlina --version` and graceful CPU-only `merlina serve` error), and publishes to PyPI via OIDC trusted publishing.

## Running Locally

```bash
# Full Python test suite (no GPU required)
pytest -q

# Fast API check (matches quick-test.yml)
pytest tests/test_api_comprehensive.py --timeout=30 -v --tb=short -x

# Frontend unit tests (Node 20+)
node --test tests/frontend/test_*.mjs
```
