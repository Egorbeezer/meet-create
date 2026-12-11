# AI Retro Facilitator — RAG + Miro + Multi-LLM Failover

Сервис сборки и фасилитации командных ретроспектив на базе 5 этапов ретроспективы (`retro.md`) и базы из 77 шаблонов досок Miro (выгруженных из Notion).

## Возможности
- **Умный диалог-фасилитатор**: ведёт по 5 шагам ретроспективы (контекст → цели → профиль команды → форматы → сценарий).
- **Двухрежимный RAG по 77 доскам Miro**:
  - `RAG_MODE=light` (облако, **< 100 МБ RAM**, без PyTorch): гибрид BM25 + символьные 3–4-граммы для русской морфологии.
  - `RAG_MODE=chroma` (локально): векторный поиск `ChromaDB` + `intfloat/multilingual-e5-small`.
- **Промт для Miro AI / Miro MCP**: генерация готового промта для автоматической сборки доски со всеми фреймами и стикерами.
- **Скрипт фасилитатора (`.md`)**: выгрузка готового плана сессии с таймингами, действиями и дословными репликами.
- **Multi-Provider LLM Failover**: автоматическое переключение `YandexGPT → DeepSeek → Groq → Gemini → OpenRouter → Ollama`.

## Автодеплой в Yandex Cloud через GitHub Actions (CI/CD)

В репозитории настроен workflow [`.github/workflows/deploy-yc.yml`](.github/workflows/deploy-yc.yml), который при каждом `git push` в `main` (или вручную через кнопку **Run workflow**) собирает Docker-образ и выкатывает новую ревизию в **Yandex Cloud Serverless Containers**.

Что нужно сделать один раз:
1. В Yandex Cloud создать (или переиспользовать) **Container Registry**, **Serverless Container** с именем `meet-create` (и включить ему публичный доступ) и **Сервисный аккаунт** с ролями `container-registry.images.pusher`, `container-registry.images.puller`, `serverless.containers.editor`.
2. Создать JSON-ключ для сервисного аккаунта.
3. В GitHub открыть **Settings → Secrets and variables → Actions** и добавить **Repository secrets**:
   - `YC_SA_JSON_CREDENTIALS` — содержимое JSON-ключа сервисного аккаунта
   - `YC_SA_ID` — ID этого сервисного аккаунта
   - `YC_FOLDER_ID` — ID каталога Yandex Cloud
   - `YC_REGISTRY_ID` — ID вашего Container Registry
   - Один или несколько LLM-ключей: `YANDEX_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` (опционально `GROQ_API_KEY`, `GEMINI_API_KEY`).

## Ручной деплой в Yandex Cloud (через Cloud Shell / yc CLI)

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
