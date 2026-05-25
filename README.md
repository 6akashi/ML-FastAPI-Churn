# 🚀 Churn Prediction Service

Сервис для обучения моделей машинного обучения и предсказания оттока клиентов на основе FastAPI.

## 🧱 Стек

- **Backend:** Python 3.12, FastAPI, scikit-learn, pandas
- **Frontend:** HTML + CSS + JavaScript (чистый, без фреймворков)
- **Модели:** Logistic Regression, Random Forest
- **Контейнеризация:** Docker

## 📁 Структура проекта

```
├── app/
│   ├── api/              # Роутеры (model_routes, predict_routes, dataset_routes)
│   ├── core/             # Конфигурация, зависимости, lifespan, exception handlers
│   ├── errors/           # Модели ошибок
│   ├── models/           # Pydantic-схемы
│   ├── services/         # Бизнес-логика (TrainingService, PredictionService, ChurnDatasetModule)
│   ├── storage/          # Репозиторий для хранения моделей и истории
│   └── main.py           # Точка входа
├── static/               # Фронтенд (index.html, style.css, script.js)
├── storage/              # Сохранённые модели и история обучений (.gitignored)
├── data/                 # Датасеты (.gitignored)
├── tests/                # Pytest тесты
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🛠 Запуск

### Локально (виртуальное окружение)

```bash
# Создать и активировать виртуальное окружение
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux / macOS

# Установить зависимости
pip install -r requirements.txt

# Запустить сервер
uvicorn app.main:app --reload
```

Сервер будет доступен по адресу: **http://localhost:8000**

### Через Docker

```bash
# Сборка образа (может занять 2-3 минуты)
docker build -t churn-app .

# Запуск контейнера
docker run -p 8000:8000 churn-app
```

Сервер будет доступен: **http://localhost:8000**

> **Важно:** В образ копируется содержимое папок `data/` и `storage/`.  
> Если у тебя нет `data/churn_dataset.csv` в контексте сборки — обучение модели будет недоступно.  
> Скопируй датасет в `data/` перед сборкой или смонтируй том:
> ```bash
> docker run -p 8000:8000 -v /путь/к/data:/app/data churn-app
> ```

## 🔌 API Endpoints

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/` | Фронтенд (SPA) |
| `GET` | `/health` | Health check сервиса |
| `GET` | `/dataset/info` | Информация о датасете |
| `GET` | `/dataset/split-info` | Разбиение датасета на train/test |
| `POST` | `/model/train` | Обучение модели |
| `GET` | `/model/status` | Статус текущей модели |
| `GET` | `/model/schema` | Схема признаков для предсказания |
| `GET` | `/model/metrics` | История обучений (последние 10) |
| `POST` | `/predict` | Предсказание (одиночное или батч) |

### Пример: обучение модели

```json
POST /model/train
{
  "model_type": "random_forest",
  "hyperparameters": {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42
  }
}
```

### Пример: предсказание

```json
POST /predict
[{
  "monthly_fee": 29.99,
  "usage_hours": 20.0,
  "support_requests": 1,
  "account_age_months": 12,
  "failed_payments": 0,
  "region": "america",
  "device_type": "mobile",
  "payment_method": "card",
  "autopay_enabled": 1
}]
```

## 📊 Формат данных (churn_dataset.csv)

Датасет должен находиться в `data/churn_dataset.csv` и содержать колонки:

| Колонка | Тип | Описание |
|---------|-----|----------|
| `monthly_fee` | float | Ежемесячная плата |
| `usage_hours` | float | Часы использования |
| `support_requests` | int | Обращения в поддержку |
| `account_age_months` | int | Возраст аккаунта (мес.) |
| `failed_payments` | int | Количество неудачных платежей |
| `region` | str | Регион (america, europe, asia, africa) |
| `device_type` | str | Тип устройства (mobile, desktop, tablet) |
| `payment_method` | str | Способ оплаты (card, paypal, crypto) |
| `autopay_enabled` | int | Автоплатёж (0/1) |
| `churn` | int | Целевая переменная: отток (1) или нет (0) |

## 🧪 Тестирование

```bash
pytest tests/ -v
```

## 📄 Лицензия

MIT