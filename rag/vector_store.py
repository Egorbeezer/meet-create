"""
Этап 2.2 (Vector Store & RAG): Векторный поиск по шаблонам Miro-досок.

Технологический стек:
- SentenceTransformers (`intfloat/multilingual-e5-small`):
  Компактная мультиязычная модель (384 измерения, ~470 МБ). Отлично понимает русский и
  английский (названия вроде Retromat, Management 3.0, Scrum, Kanban).
  Использует асимметричные префиксы: `passage: ...` при индексации и `query: ...` при поиске.
- ChromaDB (`PersistentClient`):
  Встроенная векторная база данных с хранением на диске (не нужен отдельный Docker-сервер)
  и поддержкой фильтрации по метаданным (cosine distance).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENRICHED_PATH = BASE_DIR / "data" / "boards_enriched.json"
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "miro_retro_boards"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"


class BoardVectorStore:
    def __init__(
        self,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(self, boards_path: Path = DEFAULT_ENRICHED_PATH) -> int:
        boards: list[dict[str, Any]] = json.loads(
            Path(boards_path).read_text(encoding="utf-8")
        )
        if not boards:
            return 0

        # Для E5-моделей документы обязательно кодируются с префиксом "passage: "
        passages = [f"passage: {b['search_text']}" for b in boards]
        embeddings = self.model.encode(
            passages, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        ids = [b["id"] for b in boards]
        documents = [b["search_text"] for b in boards]
        metadatas = [
            {
                "title": b["title"],
                "category": b["category"],
                "tags": ", ".join(b.get("tags", [])),
                "stages": ", ".join(b.get("retro_stages", [])),
                "tone": b["tone"],
                "best_for": b["best_for"],
                "miro_url": b.get("miro_url", ""),
                "backup_url": b.get("backup_url", ""),
                "notion_page_url": b.get("notion_page_url", ""),
            }
            for b in boards
        ]

        # upsert позволяет безопасно переиндексировать без дубликатов
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(boards)

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Ищет top_k наиболее релевантных шаблонов Miro-досок.
        Опционально фильтрует по категории (Hybrid / Metadata-filtered RAG).
        """
        # Для E5-моделей поисковый запрос кодируется с префиксом "query: "
        query_emb = self.model.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()

        where_filter = {"category": category} if category else None
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            where=where_filter,
            include=["metadatas", "distances", "documents"],
        )

        hits: list[dict[str, Any]] = []
        ids_list = results.get("ids", [[]])[0]
        metadatas_list = results.get("metadatas", [[]])[0]
        distances_list = results.get("distances", [[]])[0]

        for bid, meta, dist in zip(ids_list, metadatas_list, distances_list):
            # ChromaDB при hnsw:space="cosine" возвращает cosine distance = 1 - cosine_similarity
            similarity = round(1.0 - float(dist), 4)
            hits.append(
                {
                    "id": bid,
                    "similarity": similarity,
                    "title": meta.get("title", ""),
                    "category": meta.get("category", ""),
                    "tags": meta.get("tags", ""),
                    "stages": meta.get("stages", ""),
                    "tone": meta.get("tone", ""),
                    "best_for": meta.get("best_for", ""),
                    "miro_url": meta.get("miro_url", ""),
                    "backup_url": meta.get("backup_url", ""),
                }
            )
        return hits

    @staticmethod
    def format_context_for_llm(hits: list[dict[str, Any]]) -> str:
        """Форматирует найденные доски в компактный блок контекста для системного промпта LLM."""
        if not hits:
            return "Релевантные шаблоны Miro в базе не найдены."
        lines = ["Релевантные шаблоны Miro-досок из базы знаний:"]
        for idx, h in enumerate(hits, 1):
            lines.append(
                f"{idx}. **{h['title']}** (релевантность: {h['similarity']:.2f})\n"
                f"   - Категория: {h['category']} | Теги: {h['tags'] or '—'}\n"
                f"   - Этапы ретро: {h['stages']}\n"
                f"   - Тональность: {h['tone']}\n"
                f"   - Когда применять: {h['best_for']}\n"
                f"   - Ссылка на Miro: {h['miro_url'] or 'нет'} | Бэкап: {h['backup_url'] or 'нет'}"
            )
        return "\n".join(lines)
