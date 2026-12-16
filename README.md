# synthetic-data-gen

[English](README.md) · [Українська](README.uk.md)

Differentially private tabular synthetic data generator (Laplace categorical marginals, Gaussian multivariate covariance with Higham PSD projection, and `PrivacyBudget`) with a fidelity evaluator exposed via **FastAPI**.

---

## Architecture

- **Synthesizer (`synth/generator.py`)**: Fits categorical marginals with Laplace noise and numerical covariance matrices projected to positive semidefinite via Higham's method.
- **Evaluator (`synth/evaluator.py`)**: Computes KS-test / Total Variation Distance fidelity metrics comparing real and synthetic batches.
- **API (`synth/api.py`)**: Endpoints `/health`, `POST /api/v1/synthesize`, and `POST /api/v1/evaluate` (plus `GET /api/v1/generate` demo route).

## Quick Start

```bash
pip install -r requirements.txt
uvicorn synth.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Testing & Linting

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
