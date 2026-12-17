# synthetic-data-gen

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/synthetic-data-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/synthetic-data-gen/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

Генератор табличних синтетичних даних із диференційною приватністю (механізм Лапласа, багатовимірна гаусівська коваріація з проєкцією Higham PSD і `PrivacyBudget`) та оцінкою якості поверх **FastAPI**.

## Ключові особливості

- **Чітка структура на Python** — основні компоненти зосереджені в `.ruff_cache/ (0.17.5, CACHEDIR.TAG)`.
- **Автоматична перевірка** — локальні тести та GitHub Actions CI.
- **HTTP API** — надає `6` маршрутів, зокрема `GET /healthz`.

---

## Архітектура

```mermaid
flowchart LR
    CLI[Клієнт / HTTP] --> API[FastAPI / Точка входу]
    API --> SVC[Основна логіка та сховище]
```

## Структура проєкту

```text
.ruff_cache/ (0.17.5, CACHEDIR.TAG)
Dockerfile
docker-compose.yml
pyproject.toml
requirements.txt
synth/ (__init__.py, api.py, evaluator.py, generator.py...)
tests/ (test_api.py, test_evaluator.py, test_generator.py, test_privacy.py)
```

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn synth.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Ендпоїнти API

- `GET /healthz`
- `POST /api/v1/synthesize`
- `POST /api/v1/evaluate`
- `GET /api/v1/privacy/budget`
- `POST /api/v1/privacy/reset`
- `GET /api/v1/generate`

## Тестування

```bash
ruff check .
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
