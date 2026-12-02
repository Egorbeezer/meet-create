"""Фабрика RAG-хранилища: автоматически выбирает лёгкий режим для облака или ChromaDB локально."""

from __future__ import annotations

import os
from typing import Any

from rag.light_store import LightweightBoardStore


def get_board_store() -> Any:
    mode = os.getenv("RAG_MODE", "auto").lower()
    if mode == "light":
        return LightweightBoardStore()
    try:
        from rag.vector_store import BoardVectorStore

        return BoardVectorStore()
    except ImportError:
        return LightweightBoardStore()
