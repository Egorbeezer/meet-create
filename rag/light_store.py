"""
Лёгкий RAG-поисковик без PyTorch и ChromaDB (для облака: Yandex Cloud / Render / Koyeb).

Как это работает под капотом (и почему тратит < 10 МБ RAM вместо ~900 МБ):
1. На корпусе из ~77 обогащённых документов (`boards_enriched.json`) мы комбинируем:
   - BM25 по словам (учитывает редкость терминов: IDF);
   - Косинусную близость по символьным 3- и 4-граммам (решает проблему русской
     морфологии и опечаток без тяжёлых лемматизаторов: «выгорела» ~ «выгорание»).
2. Поддерживает ту же фильтрацию по `category` и возвращает точно такой же формат,
   как и ChromaDB (`BoardVectorStore`), поэтому агент и FastAPI работают с ним
   прозрачно.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENRICHED_PATH = BASE_DIR / "data" / "boards_enriched.json"

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> Counter[str]:
    cleaned = " ".join(_tokenize(text))
    grams: Counter[str] = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(max(0, len(cleaned) - n + 1)):
            grams[cleaned[i : i + n]] += 1
    return grams


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b)


class _DummyCollection:
    def __init__(self, count_val: int) -> None:
        self._count = count_val

    def count(self) -> int:
        return self._count


class LightweightBoardStore:
    def __init__(self, boards_path: Path = DEFAULT_ENRICHED_PATH) -> None:
        self.boards_path = Path(boards_path)
        self.boards: list[dict[str, Any]] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_ngrams: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self.collection = _DummyCollection(0)
        if self.boards_path.exists():
            self.build_index(self.boards_path)

    def build_index(self, boards_path: Path = DEFAULT_ENRICHED_PATH) -> int:
        self.boards = json.loads(Path(boards_path).read_text(encoding="utf-8"))
        self._doc_tokens = [_tokenize(b["search_text"]) for b in self.boards]
        self._doc_ngrams = [_char_ngrams(b["search_text"]) for b in self.boards]

        n_docs = len(self.boards) or 1
        self._avgdl = sum(len(t) for t in self._doc_tokens) / n_docs or 1.0

        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for tok in set(tokens):
                df[tok] += 1

        self._idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self.collection = _DummyCollection(len(self.boards))
        return len(self.boards)

    def _bm25(self, query_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc_tokens = self._doc_tokens[doc_idx]
        if not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for tok in query_tokens:
            if tok not in tf:
                continue
            idf = self._idf.get(tok, 0.0)
            freq = tf[tok]
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avgdl))
        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        q_ngrams = _char_ngrams(query)

        scored: list[tuple[float, dict[str, Any]]] = []
        raw_bm25: list[float] = []
        raw_ngram: list[float] = []
        candidates: list[dict[str, Any]] = []

        for idx, board in enumerate(self.boards):
            if category and board.get("category") != category:
                continue
            bm25_s = self._bm25(q_tokens, idx)
            ngram_s = _cosine_counter(q_ngrams, self._doc_ngrams[idx])
            raw_bm25.append(bm25_s)
            raw_ngram.append(ngram_s)
            candidates.append(board)

        max_bm25 = max(raw_bm25) if raw_bm25 and max(raw_bm25) > 0 else 1.0
        for bm25_s, ngram_s, board in zip(raw_bm25, raw_ngram, candidates):
            # Гибридный скор: 45% точные слова (BM25) + 55% морфология (char n-grams)
            hybrid = 0.45 * (bm25_s / max_bm25) + 0.55 * ngram_s
            scored.append((hybrid, board))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[dict[str, Any]] = []
        for score, b in scored[:top_k]:
            hits.append(
                {
                    "id": b["id"],
                    "similarity": round(float(score), 4),
                    "title": b["title"],
                    "category": b["category"],
                    "tags": ", ".join(b.get("tags", [])),
                    "stages": ", ".join(b.get("retro_stages", [])),
                    "tone": b["tone"],
                    "best_for": b["best_for"],
                    "miro_url": b.get("miro_url", ""),
                    "backup_url": b.get("backup_url", ""),
                }
            )
        return hits

    @staticmethod
    def format_context_for_llm(hits: list[dict[str, Any]]) -> str:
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
