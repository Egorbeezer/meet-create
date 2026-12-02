FROM python:3.12-slim

WORKDIR /app

# Устанавливаем CPU-версию PyTorch, чтобы образ оставался лёгким (~1.5 ГБ вместо ~5 ГБ с CUDA)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
