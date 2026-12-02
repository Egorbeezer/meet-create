# AI Retro Facilitator — RAG + Miro + Multi-LLM Failover

Сервис сборки и фасилитации командных ретроспектив на базе методики Эстер Дерби (`retro.md`) и базы из 77 шаблонов досок Miro (выгруженных из Notion).

## Возможности
- **Умный диалог-фасилитатор**: ведёт по 5 шагам Эстер Дерби (контекст → цели → профиль команды → форматы → сценарий).
- **Двухрежимный RAG по 77 доскам Miro**:
  - `RAG_MODE=light` (облако, **< 100 МБ RAM**, без PyTorch): гибрид BM25 + символьные 3–4-граммы для русской морфологии.
  - `RAG_MODE=chroma` (локально): векторный поиск `ChromaDB` + `intfloat/multilingual-e5-small`.
- **Промт для Miro AI / Miro MCP**: генерация готового промта для автоматической сборки доски со всеми фреймами и стикерами.
- **Скрипт фасилитатора (`.md`)**: выгрузка готового плана сессии с таймингами, действиями и дословными репликами.
- **Multi-Provider LLM Failover**: автоматическое переключение `YandexGPT → DeepSeek → Groq → Gemini → OpenRouter → Ollama`.

## Деплой в Yandex Cloud (Serverless Containers, Free Tier)

Лёгкий `Dockerfile` собирается в образ ~180 МБ и потребляет < 100 МБ RAM.

```bash
# 1. Авторизация в Yandex Cloud CLI и сборка образа в Container Registry
yc container registry create --name meet-create-reg
yc container registry configure-docker

docker build -t cr.yandex/<REGISTRY_ID>/meet-create:latest .
docker push cr.yandex/<REGISTRY_ID>/meet-create:latest

# 2. Создание и деплой Serverless Container (порт 8080)
yc serverless container create --name meet-create
yc serverless container revision deploy \
  --container-name meet-create \
  --image cr.yandex/<REGISTRY_ID>/meet-create:latest \
  --cores 1 --memory 512MB --concurrency 4 --execution-timeout 60s \
  --service-account-id <SERVICE_ACCOUNT_ID> \
  --environment RAG_MODE=light,ENABLE_OLLAMA_FALLBACK=false,YANDEX_API_KEY=<KEY>,YANDEX_FOLDER_ID=<FOLDER_ID>

# 3. Сделать контейнер публичным (доступным по ссылке для всех)
yc serverless container allow-unauthenticated-invoke meet-create
```

## Локальный запуск (с ChromaDB + Ollama)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_notion_boards.py
python scripts/enrich_boards.py
python scripts/build_index.py

RAG_MODE=chroma uvicorn app.main:app --host 0.0.0.0 --port 8000
```
