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

from agent.facilitator import (  # noqa: E402
    RETRO_READY_RE,
    RetroFacilitator,
    extract_quick_replies,
    fallback_quick_replies,
    filter_final_quick_replies,
    looks_like_final_scenario,
    sanitize_quick_replies,
)
from agent.llm_client import LLMClient  # noqa: E402
from rag import get_board_store  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    vector_store = get_board_store()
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
    title="Мит-Крит",
    description="Сервис сборки ретроспектив на базе 77 шаблонов Miro и 5 этапов ретроспективы.",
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
    prev_quick_replies: list[str] = Field(default_factory=list)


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
        # Потоково отправляем токены ответа LLM, скрывая служебные теги (<retro_ready/> и <quick_replies>)
        tag_open = "<quick_replies"
        ready_prefix = "<retro_ready"
        raw_buffer = ""
        sent_len = 0
        in_quick_replies = False
        try:
            async for chunk in token_stream:
                raw_buffer += chunk
                if in_quick_replies:
                    continue

                lower_buf = raw_buffer.lower()
                tag_idx = lower_buf.find(tag_open)
                if tag_idx != -1:
                    if tag_idx > sent_len:
                        to_send = RETRO_READY_RE.sub("", raw_buffer[sent_len:tag_idx]).rstrip()
                        if to_send:
                            yield f"event: token\ndata: {json.dumps({'text': to_send}, ensure_ascii=False)}\n\n"
                    sent_len = tag_idx
                    in_quick_replies = True
                    continue

                # Удерживаем возможный неполный тег (<quick_replies или <retro_ready/>) в конце буфера
                hold_back = 0
                tail_lower = lower_buf[sent_len:]
                last_lt = tail_lower.rfind("<")
                if last_lt != -1 and len(tail_lower) - last_lt <= 16:
                    candidate = tail_lower[last_lt:]
                    if (
                        tag_open.startswith(candidate)
                        or ready_prefix.startswith(candidate)
                        or candidate.startswith(ready_prefix)
                    ):
                        hold_back = len(candidate)

                safe_end = len(raw_buffer) - hold_back
                if safe_end > sent_len:
                    to_send = RETRO_READY_RE.sub("", raw_buffer[sent_len:safe_end])
                    sent_len = safe_end
                    if to_send:
                        yield f"event: token\ndata: {json.dumps({'text': to_send}, ensure_ascii=False)}\n\n"

            if not in_quick_replies and sent_len < len(raw_buffer):
                to_send = RETRO_READY_RE.sub("", raw_buffer[sent_len:])
                if to_send:
                    yield f"event: token\ndata: {json.dumps({'text': to_send}, ensure_ascii=False)}\n\n"

            has_ready_tag = bool(RETRO_READY_RE.search(raw_buffer))
            clean_text, options = extract_quick_replies(raw_buffer)
            is_ready = has_ready_tag or looks_like_final_scenario(clean_text)

            if is_ready:
                yield f"event: boards\ndata: {json.dumps(boards, ensure_ascii=False)}\n\n"
                yield f"event: ready\ndata: {json.dumps({'ready': True}, ensure_ascii=False)}\n\n"

            options = sanitize_quick_replies(
                options=options,
                assistant_text=clean_text,
                history=history_dicts,
                user_message=req.message,
                is_ready=is_ready,
                prev_quick_replies=req.prev_quick_replies,
            )
            if options:
                yield f"event: quick_replies\ndata: {json.dumps(options, ensure_ascii=False)}\n\n"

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
    miro_prompt: str | None = None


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
    bundle = await facilitator.generate_artifacts_bundle(history_dicts, boards)
    return {
        "prompt": bundle["miro_prompt"],
        "script_md": bundle["facilitator_script"],
        "filename": "retro_facilitator_script.md",
    }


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
    miro_prompt = (req.miro_prompt or "").strip()
    if not miro_prompt:
        bundle = await facilitator.generate_artifacts_bundle(history_dicts, boards)
        return {
            "script_md": bundle["facilitator_script"],
            "filename": "retro_facilitator_script.md",
            "miro_prompt": bundle["miro_prompt"],
        }
    script_md = await facilitator.generate_facilitator_script(
        history_dicts, boards, miro_prompt=miro_prompt
    )
    return {
        "script_md": script_md,
        "filename": "retro_facilitator_script.md",
        "miro_prompt": miro_prompt,
    }

