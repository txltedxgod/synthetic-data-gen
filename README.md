# synthetic-data-gen

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/synthetic-data-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/synthetic-data-gen/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

Differentially private tabular synthetic data generator (Laplace categorical marginals, Gaussian multivariate covariance with Higham PSD projection, and `PrivacyBudget`) with a fidelity evaluator exposed via **FastAPI**.

## Highlights

- **Focused Python codebase** — structured around `.ruff_cache/ (0.17.5, CACHEDIR.TAG)`.
- **Automated verification** — includes local checks and GitHub Actions CI.
- **HTTP API** — exposes `6` documented route(s) including `GET /healthz`.

---

## Architecture

```mermaid
flowchart LR
    CLI[Client / HTTP] --> API[FastAPI / App Entrypoint]
    API --> SVC[Core Logic & Storage]
```

## Project layout

```text
.ruff_cache/ (0.17.5, CACHEDIR.TAG)
Dockerfile
docker-compose.yml
pyproject.toml
requirements.txt
synth/ (__init__.py, api.py, evaluator.py, generator.py...)
tests/ (test_api.py, test_evaluator.py, test_generator.py, test_privacy.py)
```

## Quick start

```bash
pip install -r requirements.txt
uvicorn synth.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## API endpoints

- `GET /healthz`
- `POST /api/v1/synthesize`
- `POST /api/v1/evaluate`
- `GET /api/v1/privacy/budget`
- `POST /api/v1/privacy/reset`
- `GET /api/v1/generate`

## Testing

```bash
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
