# === Билд-стадия ===
FROM python:3.12-slim AS builder

WORKDIR /build

# Устанавливаем системные зависимости (если нужны для numpy/scikit-learn)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Копируем и устанавливаем зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# === Финальная стадия ===
FROM python:3.12-slim

WORKDIR /app

# Копируем установленные пакеты из билд-стадии
COPY --from=builder /root/.local /root/.local

# Добавляем пользовательские бинарники в PATH
ENV PATH=/root/.local/bin:$PATH

# Копируем исходный код проекта
COPY app/ app/
COPY static/ static/
COPY data/ data/
COPY storage/ storage/

# Создаём необходимые папки (на случай, если data/storage пустые)
RUN mkdir -p storage data

# Открываем порт
EXPOSE 8000

# Запускаем сервер
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]