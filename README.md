# AI Retro Facilitator — RAG + Miro + Ollama

Сервис сборки и фасилитации командных ретроспектив на базе методики Эстер Дерби (`retro.md`) и базы из 77 шаблонов досок Miro (выгруженных из Notion).

## Архитектура

```mermaid
flowchart LR
    U["Пользователь (Web UI)"] -->|SSE Chat| API["FastAPI Backend"]
    API --> AG["RetroFacilitator (Agent)"]
    AG -->|Query + Category Filter| RAG["ChromaDB + multilingual-e5-small"]
    RAG -->|Top-K Miro Boards + Backup URLs| AG
    AG -->|Static System Prompt + RAG Context| LLM["Ollama (qwen2.5:3b) / OpenAI API"]
    LLM -->|Streaming Tokens| U
```

## Ключевые инженерные решения
1. **ETL из Notion (`scripts/fetch_notion_boards.py`)**: динамическое чтение схемы коллекции через внутреннее JSON API Notion (`/api/v3/loadPageChunk` + `/api/v3/queryCollection`) без хрупкого HTML-парсинга.
2. **Document Enrichment (`scripts/enrich_boards.py`)**: семантическое обогащение коротких метафорических названий досок (тональность, этапы Эстер Дерби, состояние команды) для высокого Recall в RAG.
3. **Асимметричный RAG (`rag/vector_store.py`)**: `intfloat/multilingual-e5-small` с префиксами `passage:` / `query:` + фильтрация по метаданным (`category`) в ChromaDB.
4. **Prompt Caching & Grounding (`agent/facilitator.py`)**: системный промпт `retro.md` остаётся статичным для KV-кэширования в Ollama, а найденные доски подмешиваются в текущий ход с запретом на выдумывание URL.
5. **Streaming UX (`app/main.py`)**: Server-Sent Events мгновенно обновляют панель досок Miro и потоково выводят ответ модели.

## Запуск проекта

```bash
# 1. Установка зависимостей
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Сбор и обогащение базы + индексация в ChromaDB
python scripts/fetch_notion_boards.py
python scripts/enrich_boards.py
python scripts/build_index.py

# 3. Запуск локальной LLM (Ollama)
ollama serve &
ollama pull qwen2.5:3b

# 4. Запуск веб-сервиса
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

После запуска откройте:
- Веб-интерфейс: `http://localhost:8000`
- Swagger API Docs: `http://localhost:8000/docs`
