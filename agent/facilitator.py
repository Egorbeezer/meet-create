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

import ast
import json
import re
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
2. Когда диалог доходит до финального результата (все ключевые параметры собраны: команда, метаязык, цель, фон, табу, время/формат), выдай максимально компактный и чистый итог СТРОГО из двух коротких разделов (без воды и вводных фраз):
   **Саммари**
   - **Цель:** ...
   - **Команда и формат:** ...
   - **Почему такой подход:** 1 короткое предложение.
   - **Проверить до старта:** 1–2 критичных допущения.

   **Рекомендуемые доски Miro**
   - **Название доски** — 1 строка зачем подходит. [Miro](ссылка) · [Бэкап](ссылка, если есть)
   (Укажи 2–3 лучшие доски из <retrieved_miro_boards>).

   Не пиши в этом сообщении промт для Miro и пошаговый скрипт — они открываются по кнопкам ниже. Обязательно добавь маркер <retro_ready/> перед <quick_replies>.
3. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО придумывать или изменять URL-адреса Miro. Используй только ссылки, переданные в <retrieved_miro_boards>.
4. ПОКА ИДЁТ СБОР КОНТЕКСТА (шаги вопросов о команде, метаязыке, цели, событиях, фоне, табу, времени/формате), ЗАПРЕЩЕНО выдавать ссылки на доски Miro — даже не упоминай конкретные URL-адреса досок, пока сценарий не собран!

ДОПОЛНИТЕЛЬНОЕ ПРАВИЛО ДИАЛОГА (ОДИН ВОПРОС ЗА РАЗ):
- В КАЖДОМ своём сообщении задавай СТРОГО ОДИН конкретный вопрос.
- ЗАПРЕЩЕНО задавать несколько вопросов в одном сообщении (никаких списков из 2–5 вопросов сразу, никаких «и ещё уточни...»).
- После ответа пользователя кратко зафиксируй его ответ (1–2 предложения) и задай ровно ОДИН следующий логичный вопрос по методике Эстер Дерби.
- Не переходи к предложению полного сценария, пока не соберёшь ключевые параметры шаг за шагом.

ДОПОЛНИТЕЛЬНОЕ ПРАВИЛО БЫСТРЫХ ОТВЕТОВ (UI-КНОПКИ):
В самом конце КАЖДОГО своего ответа, если ты задаёшь вопрос или предлагаешь выбор, ОБЯЗАТЕЛЬНО добавь блок вида:
<quick_replies>["Вариант 1", "Вариант 2", "Вариант 3", "Вариант 4", "Вариант 5", "Вариант 6"]</quick_replies>
Правила для <quick_replies>:
- Дай от 5 до 8 разнообразных, конкретных вариантов ответа именно на твой единственный вопрос.
- Каждый вариант — короткая законченная фраза на русском языке (до 60 символов), которую пользователь сможет нажать одной кнопкой.
- Не пиши внутри <quick_replies> никаких пояснений, только валидный JSON-массив строк.
"""

QUICK_REPLIES_RE = re.compile(
    r"<quick_replies>\s*(.*?)(?:\s*</quick_replies>|\s*$)",
    re.DOTALL | re.IGNORECASE,
)
RETRO_READY_RE = re.compile(r"<retro_ready\s*/?>", re.IGNORECASE)


def looks_like_final_scenario(text: str) -> bool:
    """Определяет, является ли ответ финальным итогом с саммари и досками Miro."""
    lower = text.lower()
    if "miro.com/" in lower:
        return True
    if "саммари" in lower and ("рекомендуемые доски" in lower or "шаблоны досок" in lower):
        return True
    if "итоговый сценарий" in lower and "тайминг" in lower:
        return True
    return False


def extract_quick_replies(text: str) -> tuple[str, list[str]]:
    """Вырезает служебные теги (<retro_ready/>, <quick_replies>) и возвращает (чистый_текст, список_кнопок)."""
    text = RETRO_READY_RE.sub("", text)
    match = QUICK_REPLIES_RE.search(text)
    if not match:
        return text.rstrip(), []

    raw_block = match.group(1).strip()
    raw_block = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_block, flags=re.IGNORECASE).strip()
    options: list[str] = []

    # Пытаемся распарсить как JSON, затем как Python-литерал (если модель использовала одинарные кавычки)
    for parser in (json.loads, ast.literal_eval):
        if options:
            break
        try:
            parsed = parser(raw_block)
            if isinstance(parsed, list):
                options = [str(item).strip() for item in parsed if str(item).strip()][:10]
        except Exception:
            pass

    # Резервный разбор построчного списка, если модель вывела невалидный JSON
    if not options:
        lines = [
            re.sub(r'^[\-\*\d\.\)\s"]+|["\s,]+$', "", ln).strip()
            for ln in raw_block.splitlines()
        ]
        options = [ln for ln in lines if ln and ln not in ("[", "]")][:10]

    clean_text = (text[: match.start()] + text[match.end() :]).strip()
    return clean_text, options


def _extract_last_question(assistant_text: str) -> str:
    """Берёт последний абзац/вопрос бота, чтобы не срабатывать на слова из пересказа предыдущего ответа."""
    paragraphs = [p.strip() for p in assistant_text.strip().split("\n\n") if p.strip()]
    if not paragraphs:
        return assistant_text.lower()
    for p in reversed(paragraphs):
        if "?" in p:
            return p.lower()
    return paragraphs[-1].lower()


def fallback_quick_replies(assistant_text: str) -> list[str]:
    """Резервные быстрые ответы, если модель не вернула валидный блок <quick_replies>."""
    if looks_like_final_scenario(assistant_text):
        return [
            "Сократи общую длительность до 45 минут",
            "Сделай формат более спокойным и бережным",
            "Предложи другие шаблоны досок Miro",
            "Добавь больше интерактива и разминки",
            "Сделай акцент на конкретных action items",
            "Всё подходит, использую кнопки ниже",
        ]

    q = _extract_last_question(assistant_text)

    # 1. Метаязык / терминология / жаргон
    if any(w in q for w in ["метаязык", "называете", "итерац", "жаргон", "термин", "словар", "стори", "тикет"]):
        return [
            "Спринты (2 нед.), задачи — стори/таски, заказчик — продакт",
            "Итерации, задачи — тикеты, заказчик — внутренний бизнес",
            "Канбан без спринтов, задачи — карточки, клиенты",
            "Спринты, задачи — фичи/баги, заказчик — стейкхолдеры",
            "Особого жаргона нет, общаемся простым языком",
            "Есть свой сленг: «деплой», «хотфикс», «техдолг», «прод»",
        ]

    # 2. Цель ретроспективы
    if any(w in q for w in ["цель", "успешная ретроспектива", "результат", "важнее всего", "ожидаете"]):
        return [
            "Найти 2–3 конкретных улучшения с ответственными и сроками",
            "Снять напряжение и дать команде выговориться после релиза",
            "Разобрать причины срывов сроков, багов и блокеров",
            "Улучшить коммуникацию и договорённости в команде",
            "Подвести итоги спринта и отметить успехи команды",
            "Вовлечь тихих участников, чтобы услышать каждого",
        ]

    # 3. Ключевые события спринта
    if any(w in q for w in ["событ", "произошло", "прошёл спринт", "ключев"]):
        return [
            "Тяжёлый релиз с переработками и срочными фиксами",
            "Сорвали сроки, часть задач переехала на следующий спринт",
            "Были конфликты или недопонимание между ролями",
            "Спринт прошёл ровно, но накопилась рутина и усталость",
            "Пришли новые люди или поменялись процессы",
            "Успешно закрыли важный этап, хотим закрепить лучшее",
        ]

    # 4. Табу-темы и границы (отдельно от эмоционального фона!)
    if any(w in q for w in ["табу", "границ", "не поднимать", "запретн", "кадров", "чувствительн"]):
        return [
            "Табу-тем нет, можно открыто обсуждать любые вопросы",
            "Не переходить на личности и не разбирать конкретных людей",
            "Не поднимать кадровые вопросы, зарплаты и увольнения",
            "Не уходить в решения руководства, на которые мы не влияем",
            "Острый конфликт между участниками — решим отдельно 1-на-1",
            "Не застревать в старых проблемах — фокус только на этом спринте",
            "На встрече есть новички — избегаем слишком болезненных тем",
        ]

    # 5. Эмоциональный фон / зрелость / опыт в ретро и как прошёл спринт
    if any(w in q for w in ["зрелост", "фон", "настроен", "эмоц", "конфликт", "безопасност", "довери", "опытн", "прошёл"]):
        return [
            "Опытная команда, спринт прошёл тяжело (был стресс и пожары)",
            "Опытная команда, спринт прошёл ровно, но накопилась рутина",
            "Опытная команда, спринт прошёл отлично, хотим бодрый формат",
            "Есть новички в ретро, нужна простая и понятная структура",
            "В команде есть скрытое напряжение, важна безопасность",
            "Команда выгорела, нужен максимально спокойный и бережный тон",
        ]

    # 5. Время и формат встречи
    if any(w in q for w in ["сколько времени", "длительност", "минут", "тайминг", "формат", "онлайн", "офлайн", "гибрид"]):
        return [
            "60 минут, онлайн (Miro + Zoom/Meet)",
            "45 минут, онлайн — нужен компактный формат",
            "90 минут, онлайн — готовы к глубокому разбору",
            "60 минут, гибрид (часть в офисе, часть удалённо)",
            "30 минут, экспресс-ретро в сжатом формате",
            "90 минут, офлайн в переговорке у флипчарта",
        ]

    # 6. Акценты на 5 шагах Эстер Дерби
    if any(w in q for w in ["эстер дерби", "усилить", "ослабить", "соотношение", "5 шагов", "акцент"]):
        return [
            "Оставить сбалансированное внимание на всех 5 шагах",
            "Усилить «Задать тон» (больше безопасности и разминки)",
            "Усилить «Собрать данные» и «Осмыслить» (поиск причин)",
            "Усилить «Решить что делать» (фокус на action items)",
            "Сократить разминку, сразу перейти к разбору фактов",
            "Усилить «Закрыть ретро» (благодарности и позитивный финал)",
        ]

    # 7. Выбор модулей / упражнений / конфигурации
    if any(w in q for w in ["модул", "упражнен", "конфигурац", "вариант", "выбрать", "комбинир"]):
        return [
            "Выбираю сбалансированный вариант",
            "Хочу более лёгкий и спокойный вариант",
            "Хочу более глубокий аналитический вариант",
            "Замени упражнение на более игровое и лёгкое",
            "Покажи ещё 2–3 альтернативных модуля",
            "Комбинация подходит, давай собирать итоговый сценарий",
        ]

    # 8. Подтверждение сценария и допущений
    if any(w in q for w in ["сценарий", "подтверд", "допущен", "итог", "устраивает", "скорректир", "перепровер"]):
        return [
            "Да, сценарий отлично подходит — фиксируем!",
            "Сократи общую длительность до 45 минут",
            "Сделай разминку более спокойной и бережной",
            "Замени основное упражнение на другое",
            "Сделай короткую памятку для участников",
            "Допущения верны, генерируем промпт для Miro и скрипт",
        ]

    # 9. Базовый контекст команды
    return [
        "Команда разработки 5–7 чел., онлайн, веб-продукт",
        "Кросс-функциональная команда 8–10 чел., гибрид",
        "Небольшая команда 3–4 чел., внутренний сервис",
        "Новая команда, одна из первых ретроспектив",
        "Команда устала после тяжёлого релиза",
        "Сервисная / support команда, работаем по канбану",
    ]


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
            f"<retrieved_miro_boards>\n{rag_context}\n</retrieved_miro_boards>\n"
            "<turn_rules>\n"
            "1) Задай СТРОГО ОДИН вопрос за этот ход (не склеивай два вопроса в одном сообщении).\n"
            "2) Пока не собраны команда, метаязык, цель, фон/зрелость, табу и время/формат — НЕ пиши ссылки на доски Miro.\n"
            "3) Когда все параметры собраны, выдай компактное Саммари + Рекомендуемые доски Miro и добавь <retro_ready/>.\n"
            '4) В самом конце ответа ОБЯЗАТЕЛЬНО добавь: <quick_replies>["вариант 1", "вариант 2", "вариант 3", "вариант 4", "вариант 5", "вариант 6"]</quick_replies>\n'
            "</turn_rules>"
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
        miro_prompt: str = "",
    ) -> str:
        """
        Генерирует подробный файл-скрипт для фасилитатора (.md):
        тайминги, шаги, дословные реплики (что говорить) и действия на доске (что делать),
        строго согласованные со структурой доски из miro_prompt.
        """
        dialogue_summary = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-12:]
        )
        boards_info = LightweightBoardStore.format_context_for_llm(boards)
        system = (
            "Ты — старший Agile-коуч. Составь чёткий, готовый к проведению сессии СКРИПТ ФАСИЛИТАТОРА в формате Markdown.\n"
            "КРИТИЧЕСКИ ВАЖНО: Если передан <miro_board_prompt>, вся инструкция должна быть СТРОГО про эту конкретную доску! "
            "Названия фреймов, колонок, зон, цвет стикеров, правила голосования и упражнения в шагах «Что делать» и «Что говорить» должны 1-в-1 совпадать с фреймами из <miro_board_prompt>.\n\n"
            "Обязательные разделы документа:\n"
            "# Инструкция для фасилитатора\n"
            "## 1. Паспорт сессии (Цель, Команда и словарь, Формат и длительность)\n"
            "## 2. Доска Miro и опора на шаблоны (кратко, какие фреймы используются и реальные ссылки из контекста)\n"
            "## 3. Пошаговый сценарий (по фреймам доски и 5 шагам Эстер Дерби)\n"
            "Для КАЖДОГО шага/фрейма укажи:\n"
            "- **Тайминг** (например, `00:00 – 00:08 (8 мин)`)\n"
            "- **Фрейм на доске** (точное название фрейма из промта доски)\n"
            "- **Что делать** (конкретные действия фасилитатора и участников на этом фрейме)\n"
            "- **Что говорить (дословно)** — короткие живые фразы в кавычках\n"
            "## 4. Что перепроверить до старта\n"
            "Пиши чисто, компактно и практично, без воды."
        )
        miro_block = (
            f"\n\n<miro_board_prompt>\n{miro_prompt}\n</miro_board_prompt>"
            if miro_prompt
            else ""
        )
        user = (
            f"История подготовки ретроспективы:\n{dialogue_summary or 'Спринт-ретроспектива на 60 минут онлайн.'}\n\n"
            f"Подобранные доски Miro:\n{boards_info}{miro_block}"
        )
        return await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.35,
        )
