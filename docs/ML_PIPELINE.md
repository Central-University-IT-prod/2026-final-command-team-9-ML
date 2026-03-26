# ML Pipeline Documentation

## Обзор

В проекте две независимые ML-модели. Каждая имеет свой пайплайн обучения и деплоится
как часть единого ML-сервиса.

```
Сырые данные
    │
    ├── Engagement Pipeline ──────────────────────────────────────────────────┐
    │   games_data_product_case_032026.csv                                    │
    │   → build_features() → train_and_evaluate() → engagement_model.pkl     │
    │                                                                         │
    └── Hand Strength Pipeline ───────────────────────────────────────────────┤
        случайно сгенерированные колоды + симуляция матчей                   │
        → extract_deck_features() → train() → hand_strength_model.pkl        │
                                                                              ↓
                                                                      ML-сервис (FastAPI)
                                                                      POST /v1/engagement/score
                                                                      POST /v1/hand-strength/score
```

---

## 1. Engagement Pipeline

**Задача:** бинарная классификация — выполнит ли игрок игровое задание (`game_task_done_flg`).
Сильный дисбаланс классов: 2.4% позитивных примеров.

### Файлы

| Файл | Роль |
|------|------|
| `data/games_data_product_case_032026.csv` | Исходные данные |
| `scripts/engagement/train.py` | Полный пайплайн обучения — запускать руками |
| `ml/app/engagement/service.py` | Инференс в продакшне |
| `data/engagement_model.pkl` | Артефакт модели (не коммитится в git) |
| `data/engagement_segments.csv` | Сегментная статистика по всему датасету |

### Шаги пайплайна

#### Шаг 1 — Загрузка и очистка данных
```
scripts/engagement/train.py → load_data()
```
- Читает CSV с разделителем `;`
- Фиксирует десятичную запятую в колонке `mb_session_all_count` (исходные данные содержат `","` вместо `"."`)

#### Шаг 2 — Feature Engineering
```
scripts/engagement/train.py → build_features()
```
19 признаков из 5 исходных колонок:

| Группа | Признаки |
|--------|----------|
| Банковские карты | `deb_card_flg`, `cred_card_flg`, `has_both_cards` |
| Сессии (log) | `log_mb_sessions`, `log_wordle`, `log_quizi`, `log_total_game` |
| Сессии (raw) | `mb_sessions`, `wordle_sessions`, `quizi_sessions`, `total_game_sessions` |
| Флаги активности | `played_wordle`, `played_quizi`, `played_any_game`, `played_both_games` |
| Разнообразие | `game_diversity` — насколько равномерно распределена активность между играми |
| Кросс-признаки | `bank_x_game`, `active_bank_and_game` |
| Тир активности | `mb_tier` — 5 бакетов по количеству MB-сессий |

Логарифмирование применяется из-за сильной правосторонней асимметрии счётчиков сессий.

#### Шаг 3 — Обучение и выбор модели
```
scripts/engagement/train.py → train_and_evaluate()
```
Обучаются три модели параллельно:

| Модель | Особенности |
|--------|-------------|
| `LogisticRegression` | Pipeline со StandardScaler, `class_weight="balanced"`, `C=0.1` |
| `GradientBoosting` | 200 деревьев, `max_depth=4`, `learning_rate=0.05`, sample weights |
| `RandomForest` | 200 деревьев, `max_depth=8`, `class_weight="balanced"` |

Разделение: 80% train / 20% test, стратификация по целевой переменной.
Дисбаланс классов обрабатывается через `class_weight="balanced"` и `compute_sample_weight`.

Выбор лучшей модели — по **PR-AUC** (правильная метрика при дисбалансе, ROC-AUC
оптимистичен когда негативного класса на порядок больше).

Валидация: 5-fold Stratified Cross-Validation по ROC-AUC.

#### Шаг 4 — Оценка и визуализации
```
scripts/engagement/train.py → plot_feature_importance()
                            → plot_curves()
                            → plot_score_distribution()
```

| Артефакт | Что показывает |
|----------|----------------|
| `data/feature_importance.png` | Top-15 признаков для GradientBoosting и RandomForest |
| `data/roc_pr_curves.png` | ROC и PR-кривые всех трёх моделей |
| `data/score_distribution.png` | Распределение скора по классам + охват при разных порогах |

#### Шаг 5 — Сегментация
```
scripts/engagement/train.py → build_segment_table()
```
Скорит весь датасет лучшей моделью и разбивает на 4 сегмента:

| Сегмент | Порог |
|---------|-------|
| `cold` | 0.0 – 0.1 |
| `warm` | 0.1 – 0.3 |
| `hot` | 0.3 – 0.5 |
| `super_engaged` | 0.5+ |

Результат сохраняется в `data/engagement_segments.csv` со статистикой по каждому сегменту.

#### Шаг 6 — Сохранение модели
```
scripts/engagement/train.py → save_model()
```
Сохраняется pickle с метаданными:
```python
{
    "model": <лучшая sklearn-модель>,
    "feature_names": [...],   # список из 19 признаков
    "best_model_name": "GradientBoosting",
    "version": "1.0",
}
```

### Как запустить

```bash
cd ml/
pip install -r requirements.txt
python scripts/engagement/train.py
```

Файлы появятся в `data/`: `engagement_model.pkl`, `engagement_segments.csv`, три PNG.

### Инференс в продакшне
```
ml/app/engagement/service.py → EngagementService.safe_score()
```
- Загружает модель из `ENGAGEMENT_MODEL_PATH` при старте сервиса
- Валидирует контракт: проверяет что `feature_names` в pkl совпадают с ожидаемыми
- При любой ошибке возвращает fallback `score=0.0, segment="cold"` — не роняет сервис
- Ведёт runtime-статистику: `attempts`, `errors`, `fallbacks`, `error_rate`
- Результат кэшируется в БД бэкенда через `player.engagement_score`

---

## 2. Hand Strength Pipeline

**Задача:** регрессия — предсказать относительную силу колоды из 5 карт.
Используется в матчмейкинге для подбора равных по силе соперников.

### Файлы

| Файл | Роль |
|------|------|
| `scripts/hand_strength/generate_dataset.py` | Генерация датасета через симуляцию матчей |
| `scripts/hand_strength/train.py` | Обучение модели |
| `scripts/hand_strength/evaluate.py` | Оценка качества |
| `ml/app/hand_strength/estimator.py` | Инференс в продакшне |
| `data/hand_strength_dataset.npz` | Датасет (не коммитится) |
| `data/hand_strength_model.pkl` | Артефакт модели (не коммитится) |

### Шаги пайплайна

#### Шаг 1 — Генерация датасета
```
scripts/hand_strength/generate_dataset.py → build_dataset()
```
Датасет не берётся из реальных игр — генерируется синтетически:

1. Генерируются случайные колоды (`random_deck()`) с учётом ограничений на редкость карт: не более 1 легендарной и 2 эпических
2. Для каждой пары колод симулируется N матчей (`simulate_deck_vs_deck_fast()`)
3. Каждый матч разыгрывается быстрым советником (`FastAdvisor`) — случайный плейаут без полного дерева
4. Вычисляется winrate колоды A против колоды B
5. Признак: разность фичей `features(A) - features(B)`, таргет: `winrate(A) - 0.5`
6. Каждый матчап даёт 2 примера: A vs B и B vs A (симметричность)

Параметры по умолчанию: 200 колод, 600 матчапов, 15 игр на матчап → ~1200 примеров.
Поддерживает параллельный запуск через `multiprocessing.Pool`.

#### Шаг 2 — Feature Engineering
```
ml/app/hand_strength/estimator.py → extract_deck_features()
```
63 признака на колоду:

- **55 card-level признаков** (11 на карту × 5 карт): `up`, `down`, `left`, `right`, `sum`, `max`, `min`, `spread`, `mean`, `std`, `ruleset_adjusted_mean`
- **8 deck-level признаков**: `deck_mean`, `deck_max`, `deck_min`, `deck_std`, количество сильных сторон (≥8), слабых (≤3), `coverage` (насколько слабые стороны одной карты покрываются другими), `combo_balance`

Для REVERSE-режима стороны карт инвертируются (`11 - value`) перед вычислением признаков.

В модель подаётся **разность** фичей двух колод, а не фичи напрямую — это позволяет
модели учить относительное превосходство.

#### Шаг 3 — Обучение
```
scripts/hand_strength/train.py → train_hand_strength_model()
```
Сравниваются две модели:

| Модель | Когда выбирается |
|--------|-----------------|
| `Ridge` (линейная регрессия) | если MAE на валидации ≤ MLP |
| `MLPRegressor` (64→32, ReLU) | если лучше Ridge |

Выбор по MAE на hold-out 15%.

Калибровка: предсказания всех примеров сортируются и сохраняются как `calibration_scores`.
При инференсе скор переводится в перцентиль по этому распределению → результат в `[0, 1]`.

#### Шаг 4 — Оценка
```
scripts/hand_strength/evaluate.py → evaluate_model()
                                  → evaluate_matchmaking_quality()
```

| Метрика | Что проверяет |
|---------|---------------|
| MAE, R² | Точность регрессии на тестовой выборке |
| p50/p90/p95 ошибок | Распределение ошибок |
| Accuracy предсказания победителя | Угадывает ли модель кто выиграет (200 случайных матчапов) |
| Калибровка по confidence | Точность при низкой/средней/высокой уверенности модели |

#### Шаг 5 — Сохранение модели
```
scripts/hand_strength/train.py → save_model()
```
```python
{
    "model": <Ridge или MLPRegressor>,
    "scaler": <StandardScaler>,
    "calibration_scores": np.ndarray,  # для перцентильной калибровки
}
```

### Как запустить

```bash
cd ml/
pip install -r requirements.txt

# 1. Сгенерировать датасет (занимает несколько минут)
python scripts/hand_strength/generate_dataset.py

# 2. Обучить модель
python scripts/hand_strength/train.py

# 3. Оценить качество (опционально)
python scripts/hand_strength/evaluate.py
```

### Инференс в продакшне
```
ml/app/hand_strength/estimator.py → HandStrengthEstimator.score()
                                  → compute_dpi()
```
- `score(deck, ruleset)` — возвращает перцентиль силы колоды в `[0, 1]`
- `compute_dpi(deck, hand_strength)` — Deck Power Index, взвешенная комбинация hand_strength (65%), редкости карт (20%) и максимальной стороны (15%)
- DPI используется в матчмейкинге как основной сигнал справедливости подбора

---

## 3. Деплой моделей

Обе модели деплоятся как часть единого ML-сервиса:

```
ml/
├── app/main.py          # FastAPI, загружает обе модели при старте через lifespan
├── app/routers/
│   ├── hand_strength.py # POST /v1/hand-strength/score, /score-diff
│   └── engagement.py    # POST /v1/engagement/score, /score-batch, GET /status
└── data/
    ├── hand_strength_model.pkl   # копируется в образ через COPY data/ в Dockerfile
    └── engagement_model.pkl      # копируется в образ через COPY data/ в Dockerfile
```

Модели **не коммитятся в git** — копируются вручную в `ml/data/` перед сборкой Docker-образа.
Сборка и деплой образа — через GitLab CI (`.gitlab-ci.yml`).

---

## 4. Быстрый старт (локально)

```bash
cd ml/

# Запустить сервис
docker compose up --build

# Проверить
curl http://localhost:8001/v1/health
curl http://localhost:8001/docs   # Swagger UI
```
