# ML Service

Отдельный ML-микросервис для `hand_strength` и `engagement`.

## Запуск локально

```bash
cd ml
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

## Переменные окружения

- `HAND_STRENGTH_MODEL_PATH` (default: `data/hand_strength_model.pkl`)
- `ENGAGEMENT_MODEL_PATH` (default: `data/engagement_model.pkl`)
- `PORT` (default: `8001`)
- `LOG_LEVEL` (default: `info`)

## Тренировка моделей

```bash
python scripts/hand_strength/generate_dataset.py
python scripts/hand_strength/train.py
python scripts/hand_strength/evaluate.py
python scripts/engagement/train.py
```

## Docker

```bash
docker-compose up --build
```

## Документы для ссылок (EDA и обучение)

- Шаблон и требования для ссылки на EDA: `docs/EDA.md`
- Шаблон и требования для ссылки на пайплайн обучения: `docs/ML_PIPELINE.md`
