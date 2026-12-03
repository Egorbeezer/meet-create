"""
Этап 3.2 (Orchestrator / Agent): ИИ-фасилитатор ретроспектив.

Связывает три компонента:
1. Системный промпт из retro.md (роль фасилитатора, 5 шагов Эстер Дерби,
   пошаговый диалог с уточняющими вопросами).
2. RAG-поиск по векторной базе ChromaDB (BoardVectorStore).
3. Grounding-инструкции (защита от галлюцинаций) + генераторы артефактов
   (промпт для Miro AI / MCP и подробный скрипт фасилитатора).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from agent.llm_client import LLMClient
from rag import get_board_store
from rag.light_store import LightweightBoardStore

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = BASE_DIR / "retro.md"

RAG_GROUNDING_ADDENDUM = """

---
ДОПОЛНИТЕЛЬНЫЕ ПРАВИЛА РАБОТЫ С БАЗОЙ ДОСОК MIRO (RAG):
1. Ниже в контексте <retrieved_miro_boards> тебе передаются реальные шаблоны досок Miro из базы знаний.
2. Когда диалог доходит до предложения модулей, упражнений, форматов или финального сценария, ОБЯЗАЛЬНО подбирай и рекомендуй подходящие доски из <retrieved_miro_boards>, указывая их точное название, ссылку на Miro и ссылку на бэкап (.rtb), если он есть.
3. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО придумывать или изменять URL-адреса Miro. Используй только ссылки, переданные в <retrieved_miro_boards>.
4. Пока ты на первых шагах диалога (знакомство с контекстом, целями, профилем команды), не вываливай сразу весь список досок — веди фасилитатора по одному вопросу, как требует твоя основная инструкция.
"""


class RetroFacilitator:
    def __init__(
        self,
        vector_store: Any | None = None,
        llm_client: LLMClient | None = None,
        prompt_path: Path = DEFAULT_PROMPT_PATH,
    ) -> None:
        self.vector_store = vector_store or get_board_store()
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
        messages.extend(history[-12:])

        rag_context = LightweightBoardStore.format_context_for_llm(boards)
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
        top_k: int = 3,
    ) -> tuple[str, list[dict[str, Any]]]:
        boards = self.retrieve_boards(history, user_message, top_k=top_k)
        messages = self._build_messages(history, user_message, boards)
        answer = await self.llm.chat(messages)
        return answer, boards

    async def reply_stream(
        self,
        history: list[dict[str, str]],
        user_message: str,
        top_k: int = 3,
    ) -> tuple[list[dict[str, Any]], AsyncIterator[str]]:
        boards = self.retrieve_boards(history, user_message, top_k=top_k)
        messages = self._build_messages(history, user_message, boards)
        return boards, self.llm.chat_stream(messages)

    async def generate_miro_build_prompt(
        self,
        history: list[dict[str, str]],
        boards: list[dict[str, Any]],
    ) -> str:
        """
        Генерирует готовый промт для LLM / Miro AI / Miro MCP Server,
        по которому можно автоматически создать доску со всеми фреймами и стикерами.
        """
        dialogue_summary = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-10:]
        )
        boards_info = LightweightBoardStore.format_context_for_llm(boards)
        system = (
            "Ты — эксперт по автоматизации досок Miro (Miro AI и Miro MCP Server). "
            "На основе диалога фасилитатора и подобранных шаблонов напиши чёткий, готовый к копированию ПРОМТ "
            "на русском языке для AI-помощника или MCP-агента, чтобы он создал доску в Miro с нуля.\n"
            "В промте обязательно перечисли:\n"
            "1. Название и тему доски (учитывая метаязык и настроение команды).\n"
            "2. Точный список фреймов (Frames) по 5 шагам Эстер Дерби с координатами/порядком слева направо.\n"
            "3. Для каждого фрейма: заголовок, подзаголовок-вопрос, колонки/зоны, цвет и примеры стартовых стикеров, поля для голосования (dot-voting) и блок для Action Items (кто / что / срок).\n"
            "4. Визуальный стиль и правила оформления доски.\n"
            "Выдай ТОЛЬКО сам готовый промт без лишних вступлений."
        )
        user = (
            f"Контекст подготовки ретроспективы:\n{dialogue_summary or 'Стандартная спринт-ретроспектива на 60 минут.'}\n\n"
            f"Ориентиры из базы шаблонов:\n{boards_info}"
        )
        return await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.4,
        )

    async def generate_facilitator_script(
        self,
        history: list[dict[str, str]],
        boards: list[dict[str, Any]],
    ) -> str:
        """
        Генерирует подробный файл-скрипт для фасилитатора (.md):
        тайминги, шаги, дословные реплики (что говорить) и действия на доске (что делать).
        """
        dialogue_summary = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-12:]
        )
        boards_info = LightweightBoardStore.format_context_for_llm(boards)
        system = (
            "Ты — старший Agile-коуч. Составь подробный, готовый к проведению сессии СКРИПТ ФАСИЛИТАТОРА в формате Markdown.\n"
            "Обязательные разделы документа:\n"
            "# Скрипт ретроспективы\n"
            "## 1. Паспорт сессии (Цель, Контекст и словарь команды, Формат и общая длительность)\n"
            "## 2. Рекомендуемые доски Miro (укажи ТОЛЬКО реальные ссылки и бэкапы из контекста)\n"
            "## 3. Пошаговый тайминг (5 шагов Эстер Дерби: Задать тон, Собрать данные, Осмыслить, Решить что делать, Закрыть ретро)\n"
            "Для КАЖДОГО шага обязательно укажи:\n"
            "- **Тайминг** (например, `00:00 – 00:08 (8 мин)`)\n"
            "- **Цель шага**\n"
            "- **Что делать** (конкретные действия фасилитатора и участников на доске)\n"
            "- **Что говорить (дословно)** — готовые фразы в кавычках\n"
            "## 4. Критичные допущения и чек-лист перед стартом\n"
            "Пиши конкретно, практично, без воды."
        )
        user = (
            f"История подготовки ретроспективы:\n{dialogue_summary or 'Спринт-ретроспектива на 60 минут онлайн.'}\n\n"
            f"Подобранные доски Miro:\n{boards_info}"
        )
        return await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.4,
        )
