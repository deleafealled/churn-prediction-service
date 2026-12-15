# churn-prediction-service

Сервис прогнозирования оттока клиентов (Telco Customer Churn) на FastAPI с логированием скоринга в PostgreSQL / SQLite, обратной связью по фактическому оттоку, SQL-аналитикой и миграциями Alembic.

## Датасет и сравнение моделей

Используется датасет Telco Customer Churn (7 043 записи, 19 признаков, таргет `Churn`). Стратифицированное разбиение 80/20: `train = 5 634`, `test = 1 409`. Пропуски в `TotalCharges` заполняются медианой, числовые признаки масштабируются через `StandardScaler`, категориальные кодируются `OneHotEncoder(handle_unknown="ignore")`.

Результаты на тестовой выборке из [`artifacts/metrics.json`](artifacts/metrics.json):

| Модель | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** *(выбрана)* | **0.8413** | 0.6326 | 0.6136 | 0.5043 | 0.7834 |
| CatBoost | 0.8376 | 0.6562 | 0.6156 | 0.5266 | 0.7406 |
| LightGBM | 0.8361 | 0.6479 | 0.6305 | 0.5377 | 0.7620 |

Лучшая модель по `roc_auc` (`logistic_regression`, `v1.0`) сохранена в [`artifacts/best_model.joblib`](artifacts/best_model.joblib).

![Сравнение моделей](plots/model_comparison.png)

![ROC и PR кривые](plots/roc_pr_curves.png)

![SHAP важность признаков](plots/shap_importance.png)

## Схема базы данных

- `predictions` — лог скоринговых запросов (`id`, `customer_ref`, `features_json`, `churn_probability`, `predicted_churn`, `risk_level`, `model_version`, `latency_ms`, `created_at`).
- `feedback` — фактический отклик по предсказанию (`id`, `prediction_id` FK `predictions.id` с уникальным ограничением, `actual_churn`, `comment`, `created_at`).

## Эндпоинты API

Swagger UI доступен по адресу `http://localhost:8000/docs`.

| Метод | Путь | Описание |
| --- | --- | --- |
| `GET` | `/health` | Проверка доступности БД и загруженной модели |
| `POST` | `/predict` | Скоринг одного клиента и запись результата в `predictions` |
| `POST` | `/predict/batch` | Батч-скоринг до 1000 клиентов за запрос |
| `GET` | `/predictions` | История предсказаний с пагинацией (`limit`, `offset`) и фильтром `risk_level` (`low`/`medium`/`high`) |
| `POST` | `/predictions/{prediction_id}/feedback` | Сохранение фактического оттока (`200`, `409` на дубликат, `404` если запись не найдена) |
| `GET` | `/analytics` | SQL-агрегации: общее число запросов, доля оттока, средняя вероятность, средняя задержка, распределение по `risk_level`, точность по `feedback` |

## Установка и запуск

```powershell
git clone https://github.com/deleafealled/churn-prediction-service.git
cd churn-prediction-service
```

### 1. Запуск в Docker Compose (API + PostgreSQL 16)

```bash
docker compose up --build
```

Контейнер `api` автоматически дожидается готовности PostgreSQL, применяет миграции `alembic upgrade head` и запускает `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

### 2. Локальный запуск (Python 3.12, SQLite)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Применение миграций (по умолчанию sqlite:///./churn_local.db)
.\.venv\Scripts\alembic.exe upgrade head

# Запуск сервиса
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```

Для работы с PostgreSQL локально скопируйте `.env.example` в `.env` и задайте `DATABASE_URL`.

### 3. Переобучение модели и генерация графиков

```powershell
.\.venv\Scripts\python.exe ml\train.py
```

### 4. Postman и автотесты

Коллекция запросов для всех эндпоинтов находится в [`docs/postman_collection.json`](docs/postman_collection.json).

```powershell
.\.venv\Scripts\pytest.exe -v
```
