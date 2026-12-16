# synthetic-data-gen

[English](README.md) · [Українська](README.uk.md)

Генератор табличних синтетичних даних із диференційною приватністю (механізм Лапласа, багатовимірна гаусівська коваріація з проєкцією Higham PSD і `PrivacyBudget`) та оцінкою якості поверх **FastAPI**.

---

## Архітектура

- **Синтезатор (`synth/generator.py`)**: Оцінює категоріальні розподіли з шумом Лапласа та числові коваріаційні матриці з проєкцією на додатно визначені матриці.
- **Оцінювач (`synth/evaluator.py`)**: Обчислює метрики схожості (KS-тест та Total Variation Distance) між реальними й синтетичними записами.
- **API (`synth/api.py`)**: Ендпоїнти `/health`, `POST /api/v1/synthesize` і `POST /api/v1/evaluate` (та демо-маршрут `GET /api/v1/generate`).

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn synth.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Тестування та лінтинг

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
