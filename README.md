---
title: AI Retro Facilitator
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AI Retro Facilitator — RAG + Miro + Multi-LLM Failover

Сервис сборки и фасилитации командных ретроспектив на базе методики Эстер Дерби (`retro.md`) и базы из 77 шаблонов досок Miro (выгруженных из Notion).

## Возможности
- **Умный диалог-фасилитатор**: ведёт по 5 шагам Эстер Дерби (контекст → цели → профиль команды → форматы → сценарий).
- **RAG по 77 доскам Miro**: семантический поиск (`ChromaDB` + `intfloat/multilingual-e5-small`) с фильтрацией по категориям, прямыми ссылками на доски и `.rtb`-бэкапами.
- **Промт для Miro AI / Miro MCP**: генерация готового промта для автоматической сборки доски со всеми фреймами и стикерами.
- **Скрипт фасилитатора (`.md`)**: выгрузка готового плана сессии с таймингами, действиями и дословными репликами.
- **Multi-Provider LLM Failover**: автоматическое переключение `Groq → Google Gemini → OpenRouter → Ollama` при исчерпании бесплатных лимитов (HTTP 429).

## Архитектура

```mermaid
flowchart LR
    U["Пользователь (Web UI)"] -->|SSE Chat & Export| API["FastAPI Backend"]
    API --> AG["RetroFacilitator (Agent)"]
    AG -->|Query + Category Filter| RAG["ChromaDB + multilingual-e5-small"]
    RAG -->|Top-K Miro Boards + Backup URLs| AG
    AG -->|Static System Prompt + RAG Context| LLM["Failover Router: Groq -> Gemini -> OpenRouter -> Ollama"]
    LLM -->|Streaming Tokens| U
```

## Деплой на Hugging Face Spaces (бесплатно)
1. Создайте новый Space на [huggingface.co/new-space](https://huggingface.co/new-space) с типом **Docker** (`Blank`).
2. Привяжите этот GitHub-репозиторий или запушьте код в Space.
3. В **Settings → Variables and secrets** добавьте один или несколько бесплатных API-ключей:
   - `GROQ_API_KEY` (бесплатно на console.groq.com)
   - `GEMINI_API_KEY` (бесплатно на aistudio.google.com)
   - `OPENROUTER_API_KEY` (бесплатно на openrouter.ai)
   - `ENABLE_OLLAMA_FALLBACK=false`

## Локальный запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_notion_boards.py
python scripts/enrich_boards.py
python scripts/build_index.py

uvicorn app.main:app --host 0.0.0.0 --port 8000
```
