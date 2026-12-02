"""
Этап 3.2 (Orchestrator / Agent): ИИ-фасилитатор ретроспектив.

Связывает три компонента:
1. Системный промпт из retro.md (роль фасилитатора, 5 шагов Эстер Дерби,
   пошаговый диалог с уточняющими вопросами).
2. RAG-поиск по векторной базе ChromaDB (BoardVectorStore).
3. Grounding-инструкции (защита от галлюцинаций): модель обязана использовать
   только реальные ссылки на доски Miro и бэкапы из контекста RAG.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from agent.llm_client import LLMClient
from rag.vector_store import BoardVectorStore

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = BASE_DIR / "retro.md"

RAG_GROUNDING_ADDENDUM = """

---
ДОПОЛНИТЕЛЬНЫЕ ПРАВИЛА РАБОТЫ С БАЗОЙ ДОСОК MIRO (RAG):
1. Ниже в контексте <retrieved_miro_boards> тебе передаются реальные шаблоны досок Miro из базы знаний.
2. Когда диалог доходит до предложения модулей, упражнений, форматов или финального сценария, ОБЯЗАТЕЛЬНО подбирай и рекомендуй подходящие доски из <retrieved_miro_boards>, указывая их точное название, ссылку на Miro и ссылку на бэкап (.rtb), если он есть.
3. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО придумывать или изменять URL-адреса Miro. Используй только ссылки, переданные в <retrieved_miro_boards>.
4. Пока ты на первых шагах диалога (знакомство с контекстом, целями, профилем команды), не вываливай сразу весь список досок — веди фасилитатора по одному вопросу, как требует твоя основная инструкция.
"""


class RetroFacilitator:
    def __init__(
        self,
        vector_store: BoardVectorStore | None = None,
        llm_client: LLMClient | None = None,
        prompt_path: Path = DEFAULT_PROMPT_PATH,
    ) -> None:
        self.vector_store = vector_store or BoardVectorStore()
        self.llm = llm_client or LLMClient()
        self.base_system_prompt = Path(prompt_path).read_text(encoding="utf-8").strip()

    def build_rag_query(self, history: list[dict[str, str]], user_message: str) -> str:
        """
        Собирает поисковый запрос для RAG из текущего сообщения и последних реплик
        пользователя, чтобы учитывать накопленный контекст (команда, настроение, цель).
        """
        user_turns = [
            m["content"] for m in history if m.get("role") == "user"
        ][-3:]
        user_turns.append(user_message)
        return " | ".join(user_turns)

    def retrieve_boards(
        self,
        history: list[dict[str, str]],
        user_message: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        query = self.build_rag_query(history, user_message)
        lower_q = query.lower()
        category: str | None = "Ретроспектива"
        if any(w in lower_q for w in ["запуск команд", "новая команд", "знакомств", "правил работы"]):
            category = "Запуск команды"
        elif any(w in lower_q for w in ["разминк", "чек-ин", "ледокол"]):
            category = "Разминка / чек-ин"
        elif any(w in lower_q for w in ["футуроспект", "будущ"]):
            category = "Футуроспектива"
        return self.vector_store.search(query=query, top_k=top_k, category=category)

    def _build_messages(
        self,
        history: list[dict[str, str]],
        user_message: str,
        boards: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        # System prompt остаётся 100% статичным — это позволяет Ollama кэшировать
        # KV-состояние retro.md между ходами диалога (Prompt Caching).
        system_content = f"{self.base_system_prompt}\n{RAG_GROUNDING_ADDENDUM}"
        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        # Ограничиваем окно истории последними 12 сообщениями для скорости на CPU
        messages.extend(history[-12:])

        rag_context = BoardVectorStore.format_context_for_llm(boards)
        augmented_user_message = (
            f"{user_message}\n\n"
            f"<retrieved_miro_boards>\n{rag_context}\n</retrieved_miro_boards>"
        )
        messages.append({"role": "user", "content": augmented_user_message})
        return messages

    async def reply(
        self,
        history: list[dict[str, str]],
        user_message: str,
        top_k: int = 5,
    ) -> tuple[str, list[dict[str, Any]]]:
        boards = self.retrieve_boards(history, user_message, top_k=top_k)
        messages = self._build_messages(history, user_message, boards)
        answer = await self.llm.chat(messages)
        return answer, boards

    async def reply_stream(
        self,
        history: list[dict[str, str]],
        user_message: str,
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], AsyncIterator[str]]:
        boards = self.retrieve_boards(history, user_message, top_k=top_k)
        messages = self._build_messages(history, user_message, boards)
        return boards, self.llm.chat_stream(messages)
