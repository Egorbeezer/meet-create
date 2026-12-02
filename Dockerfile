FROM python:3.12-slim

WORKDIR /app

# Лёгкий облачный режим: без PyTorch (~150 МБ образ, < 100 МБ RAM)
ENV RAG_MODE=light \
    PYTHONUNBUFFERED=1 \
    PORT=8080

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-cloud.txt

COPY . .

EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
