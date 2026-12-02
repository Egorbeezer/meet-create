"""
Этап 4.1 (Backend API): FastAPI-сервис для ИИ-фасилитатора ретроспектив.

Ключевые архитектурные решения:
1. Lifespan-инициализация: ChromaDB и модель эмбеддингов загружаются в память
   один раз при старте сервера, а не на каждом HTTP-запросе.
2. SSE (Server-Sent Events) для чата (/api/chat/stream):
   - Сразу отдаём событие `boards` с результатами RAG (пользователь мгновенно
     видит релевантные доски Miro в боковой панели).
   - Затем потоково передаём `token` по мере генерации ответа в Ollama.
3. Прямой эндпоинт поиска (/api/boards/search) для тестирования RAG и Swagger (/docs).
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agent.facilitator import RetroFacilitator  # noqa: E402
from agent.llm_client import LLMClient  # noqa: E402
from rag.vector_store import BoardVectorStore  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    vector_store = BoardVectorStore()
    if vector_store.collection.count() == 0:
        vector_store.build_index()
    llm_client = LLMClient()
    state["vector_store"] = vector_store
    state["facilitator"] = RetroFacilitator(
        vector_store=vector_store, llm_client=llm_client
    )
    yield
    state.clear()


app = FastAPI(
    title="AI Retro Facilitator (RAG + Miro + Ollama)",
    description="Сервис сборки ретроспектив на базе 77 шаблонов Miro и методики Эстер Дерби.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    store: BoardVectorStore = state["vector_store"]
    facilitator: RetroFacilitator = state["facilitator"]
    chain = [f"{p.name}:{p.model}" for p in facilitator.llm.providers]
    has_cloud = any(p.kind != "ollama" for p in facilitator.llm.providers)
    ollama_ok = False
    if any(p.kind == "ollama" for p in facilitator.llm.providers):
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{facilitator.llm.base_url}/api/tags")
                ollama_ok = r.status_code == 200
        except Exception:
            ollama_ok = False

    return {
        "status": "ok",
        "indexed_boards": store.collection.count(),
        "llm_provider": facilitator.llm.provider,
        "llm_model": facilitator.llm.model,
        "fallback_chain": chain,
        "ollama_reachable": has_cloud or ollama_ok,
    }


@app.get("/api/boards/search")
async def search_boards(
    q: str = Query(..., min_length=1, description="Поисковый запрос на русском или английском"),
    category: str | None = Query(default=None, description="Фильтр по категории"),
    top_k: int = Query(default=5, ge=1, le=15),
) -> dict[str, Any]:
    store: BoardVectorStore = state["vector_store"]
    hits = store.search(query=q, top_k=top_k, category=category or None)
    return {"query": q, "count": len(hits), "boards": hits}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    facilitator: RetroFacilitator = state["facilitator"]
    history_dicts = [m.model_dump() for m in req.history]
    boards, token_stream = await facilitator.reply_stream(
        history=history_dicts,
        user_message=req.message,
        top_k=req.top_k,
    )

    async def event_generator():
        # 1. Мгновенно отправляем найденные RAG-ом доски Miro
        yield f"event: boards\ndata: {json.dumps(boards, ensure_ascii=False)}\n\n"
        # 2. Потоково отправляем токены ответа LLM
        try:
            async for chunk in token_stream:
                yield f"event: token\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


class ExportRequest(BaseModel):
    history: list[ChatMessage] = Field(default_factory=list)
    boards: list[dict[str, Any]] = Field(default_factory=list)


@app.post("/api/export/miro-prompt")
async def export_miro_prompt(req: ExportRequest) -> dict[str, str]:
    facilitator: RetroFacilitator = state["facilitator"]
    history_dicts = [m.model_dump() for m in req.history]
    boards = req.boards
    if not boards:
        last_user = next(
            (m["content"] for m in reversed(history_dicts) if m["role"] == "user"),
            "ретроспектива спринта",
        )
        boards = facilitator.retrieve_boards(history_dicts[:-1], last_user, top_k=3)
    prompt_text = await facilitator.generate_miro_build_prompt(history_dicts, boards)
    return {"prompt": prompt_text}


@app.post("/api/export/facilitator-script")
async def export_facilitator_script(req: ExportRequest) -> dict[str, str]:
    facilitator: RetroFacilitator = state["facilitator"]
    history_dicts = [m.model_dump() for m in req.history]
    boards = req.boards
    if not boards:
        last_user = next(
            (m["content"] for m in reversed(history_dicts) if m["role"] == "user"),
            "ретроспектива спринта",
        )
        boards = facilitator.retrieve_boards(history_dicts[:-1], last_user, top_k=3)
    script_md = await facilitator.generate_facilitator_script(history_dicts, boards)
    return {"script_md": script_md, "filename": "retro_facilitator_script.md"}

