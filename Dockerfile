FROM python:3.12-slim

WORKDIR /app

# Кэш HuggingFace и права на data/ для запуска без root в Hugging Face Spaces
ENV HF_HOME=/tmp/huggingface \
    CHROMA_TELEMETRY=FALSE \
    PORT=7860

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /app/data/chroma_db && chmod -R 777 /app/data

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
