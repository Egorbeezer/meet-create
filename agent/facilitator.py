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
2. ПРИОРИТЕТ НАД ОБЩИМ ПРОМПТОМ (УХОД ОТ БОЛЬШИХ ТЕКСТОВЫХ ОТВЕТОВ):
   - Результатом работы должен быть готовый АРТЕФАКТ (доска Miro по ссылке, промт для создания доски в Miro или .md-файл фасилитатора по кнопкам ниже), а НЕ длинный текстовый сценарий по шагам в чате.
   - ЗАПРЕЩЕНО расписывать в чате пошаговый сценарий, списки вопросов по 5 шагам Эстер Дерби, текстовые структуры досок и «версии для команды» простынёй.
   - Когда все ключевые параметры собраны (команда, метаязык, цель, фон, табу, время/формат), выдай максимально компактный итог СТРОГО из двух коротких разделов (без воды и вводных фраз):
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
- В КАЖДОМ своём сообщении задавай СТРОГО ОДИН конкретный вопрос и пиши максимально кратко (2–4 строки).
- ЗАПРЕЩЕНО задавать несколько вопросов в одном сообщении (никаких списков из 2–5 вопросов сразу, никаких «и ещё уточни...»).
- После ответа пользователя кратко зафиксируй его ответ (1 предложение) и задай ровно ОДИН следующий логичный вопрос по методике Эстер Дерби.
- Не переходи к финальному итогу, пока не соберёшь ключевые параметры шаг за шагом.

ДОПОЛНИТЕЛЬНОЕ ПРАВИЛО БЫСТРЫХ ОТВЕТОВ (UI-КНОПКИ):
В самом конце КАЖДОГО своего ответа, если ты задаёшь вопрос или предлагаешь выбор, ОБЯЗАТЕЛЬНО добавь блок вида:
<quick_replies>["Вариант 1", "Вариант 2", "Вариант 3", "Вариант 4", "Вариант 5", "Вариант 6"]</quick_replies>
Правила для <quick_replies>:
- Дай от 5 до 6 разнообразных, конкретных вариантов ответа именно на твой единственный вопрос.
- Если это финальный итог с <retro_ready/>, в <quick_replies> давай ТОЛЬКО короткие правки параметров доски/артефакта (например: «Сократи тайминг до 45 минут», «Сделай доску спокойнее и бережнее», «Подбери другие шаблоны досок Miro», «Усиль блок с action items»). КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО предлагать кнопки про «полный сценарий по шагам», «структуру доски текстом» или «короткую версию для команды».
- Каждый вариант — короткая законченная фраза на русском языке (до 55 символов), которую пользователь сможет нажать одной кнопкой.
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


FINAL_TEXT_WALL_RE = re.compile(
    r"(сценарий\s+по\s+шагам|полный\s+сценарий|пошагов|структур[уа]\s+доски|короткую\s+версию\s+для\s+команды|версию\s+для\s+команды|опиши\s+шаги|использую\s+кнопки\s+ниже)",
    re.IGNORECASE,
)

FINAL_ARTIFACT_FALLBACK_REPLIES = [
    "Сократи тайминг до 45 минут",
    "Сделай доску спокойнее и бережнее",
    "Подбери другие шаблоны досок Miro",
    "Добавь больше интерактива на доску",
    "Усиль блок с action items",
]


def filter_final_quick_replies(options: list[str]) -> list[str]:
    """Отфильтровывает кнопки, провоцирующие длинные текстовые простыни вместо работы с артефактом."""
    filtered = [opt for opt in options if not FINAL_TEXT_WALL_RE.search(opt)]
    return filtered if len(filtered) >= 2 else list(FINAL_ARTIFACT_FALLBACK_REPLIES)


def fallback_quick_replies(assistant_text: str) -> list[str]:
    """Резервные быстрые ответы, если модель не вернула валидный блок <quick_replies>."""
    if looks_like_final_scenario(assistant_text):
        return list(FINAL_ARTIFACT_FALLBACK_REPLIES)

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
            "1) Пиши кратко и задавай СТРОГО ОДИН вопрос за этот ход (не склеивай два вопроса в одном сообщении).\n"
            "2) Пока не собраны команда, метаязык, цель, фон/зрелость, табу и время/формат — НЕ пиши ссылки на доски Miro.\n"
            "3) Когда все параметры собраны, выдай ТОЛЬКО компактное Саммари + Рекомендуемые доски Miro и добавь <retro_ready/> (без пошагового сценария и длинных текстов в чате).\n"
            '4) В самом конце ответа ОБЯЗАТЕЛЬНО добавь: <quick_replies>["вариант 1", "вариант 2", "вариант 3", "вариант 4", "вариант 5"]</quick_replies> (после <retro_ready/> — только короткие правки доски/артефакта, без «собери сценарий по шагам»).\n'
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
            "1. Название, общую длительность (в минутах) и тему доски (учитывая метаязык и настроение команды).\n"
            "2. Точный список фреймов (Frames) по 5 шагам Эстер Дерби с координатами/порядком слева направо "
            "и точным временем каждого фрейма в минутах (сумма минут всех фреймов строго равна общей длительности сессии).\n"
            "3. Для каждого фрейма: заголовок, подзаголовок-вопрос, таймер (точное число минут), колонки/зоны, цвет и компактные стартовые стикеры (2–3 примера, чтобы помещались по высоте), "
            "явно помечая любые демонстрационные карточки префиксом `[ПРИМЕР]`.\n"
            "4. Для голосования (dot-voting): укажи только подпись-памятку с рекомендуемым числом голосов (например: «Голосование: 3 голоса на участника — выставить вручную при запуске»). "
            "НЕ пиши, что виджет голосования уже настроен.\n"
            "5. Для Action Items: используй единый формат карточек «Кто / Что / Срок» (без выдуманных имён без пометки `[ПРИМЕР]`).\n"
            "6. Не добавляй стартовые стикеры, нарушающие табу-темы из диалога.\n"
            "7. Визуальный стиль и правила оформления доски.\n"
            "Выдай ТОЛЬКО сам готовый промт без лишних вступлений."
        )
        user = (
            f"Контекст подготовки ретроспективы:\n{dialogue_summary or 'Стандартная спринт-ретроспектива на 60 минут.'}\n\n"
            f"Ориентиры из базы шаблонов:\n{boards_info}"
        )
        return await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.35,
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
            "КРИТИЧЕСКИ ВАЖНО: Если передан <miro_board_prompt>, вся инструкция должна быть СТРОГО про эту конкретную доску!\n"
            "Правила 100% согласованности:\n"
            "1. Тайминги: длительность каждого шага в сценарии (и сумма минут) должна 1-в-1 совпадать с таймингами фреймов и баннера в <miro_board_prompt>.\n"
            "2. Названия фреймов, колонок, зон, цвет стикеров, число примеров и формат Action Items (например, карточки «Кто / Что / Срок», а не «строки») должны 1-в-1 совпадать с <miro_board_prompt>.\n"
            "3. Dot-voting: НЕ пиши, что голосование уже настроено. В шагах голосования и в чек-листе «Что перепроверить до старта» явно укажи, что количество голосов в виджете dot-voting выставляется вручную при запуске.\n"
            "4. Демо-карточки `[ПРИМЕР]`: если в <miro_board_prompt> есть любые примеры карточек/стикеров (включая примеры Action Items), перечисли их в разделе «Что перепроверить до старта» (удалить перед сессией или использовать как образец).\n"
            "5. Стартовые стикеры на границе табу-тем: если на доске есть стартовый стикер рядом с табу-темой, явно подскажи ведущему, как с ним работать (фокус только на зоне контроля команды).\n"
            "6. Реплики «Что говорить (дословно)»: ЗАПРЕЩЕНО писать заранее придуманные результаты голосования или преждевременные интерпретации до факта голосования (используй нейтральные формулировки вроде «Вот что набрало больше всего голосов — давайте разберём по факту»).\n\n"
            "Обязательные разделы документа:\n"
            "# Инструкция для фасилитатора\n"
            "## 1. Паспорт сессии (Цель, Команда и словарь, Формат и длительность)\n"
            "## 2. Доска Miro и опора на шаблоны (кратко, какие фреймы используются и реальные ссылки из контекста)\n"
            "## 3. Пошаговый сценарий (по фреймам доски и 5 шагам Эстер Дерби)\n"
            "Для КАЖДОГО шага/фрейма укажи:\n"
            "- **Тайминг** (например, `00:00 – 00:05 (5 мин)`)\n"
            "- **Фрейм на доске** (точное название фрейма из промта доски)\n"
            "- **Что делать** (конкретные действия фасилитатора и участников на этом фрейме)\n"
            "- **Что говорить (дословно)** — короткие живые фразы в кавычках без предвосхищения итогов голосования\n"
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
            temperature=0.3,
        )

    async def generate_artifacts_bundle(
        self,
        history: list[dict[str, str]],
        boards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Одновременно генерирует JSON-паспорт доски (`===BOARD_SPEC===`),
        готовый промт для Miro (`===MIRO_PROMPT===`) и скрипт фасилитатора (`===FACILITATOR_SCRIPT===`),
        затем прогоняет детерминированную Python-проверку связности и при расхождениях
        выполняет точечное автоисправление.
        """
        dialogue_summary = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-12:]
        )
        boards_info = LightweightBoardStore.format_context_for_llm(boards)
        system = (
            "Ты — эксперт по автоматизации досок Miro (Miro AI и Miro MCP Server) и старший Agile-коуч.\n"
            "Твоя задача — за ОДИН проход сгенерировать единый JSON-паспорт доски и два полностью согласованных с ним документа:\n"
            "1) `===BOARD_SPEC===` — компактный JSON-паспорт структуры и таймингов.\n"
            "2) `===MIRO_PROMPT===` — готовый ПРОМТ для создания доски в Miro.\n"
            "3) `===FACILITATOR_SCRIPT===` — подробная ИНСТРУКЦИЯ ДЛЯ ФАСИЛИТАТОРА в Markdown.\n\n"
            "ПРАВИЛА ЖЁСТКОЙ СВЯЗАННОСТИ (0 расхождений):\n"
            "1. **Единый тайминг**: сначала зафиксируй в `===BOARD_SPEC===` точную длительность каждого из 5 фреймов по шагам Эстер Дерби (сумма `minutes` строго равна `total_minutes`). "
            "Одни и те же минуты должны быть указаны на баннере/таймерах фреймов в `===MIRO_PROMPT===` и в шагах `===FACILITATOR_SCRIPT===` (включая накопительные интервалы вида `00:00 – 00:05 (5 мин)` и т.д.).\n"
            "2. **Dot-voting не настраивается автоматически**: количество голосов в виджете выставляется только вручную при запуске голосования. "
            "В `===MIRO_PROMPT===` добавляй только подпись-памятку с рекомендуемым числом голосов (например: «Голосование: 3 голоса на участника — выставить вручную при запуске»). "
            "В `===FACILITATOR_SCRIPT===` (в шаге голосования и в «Что перепроверить до старта») НЕ пиши «настроен», а прямо укажи: «Выставить вручную N голосов в виджете dot-voting при запуске».\n"
            "3. **Примеры и демо-карточки**: если на доске есть стартовые/демо-карточки или примеры (включая примеры экспериментов или Action Items), "
            "перечисли их в `example_cards` в `===BOARD_SPEC===`, помечай префиксом `[ПРИМЕР]` в `===MIRO_PROMPT===` (2–3 штуки, чтобы помещались по высоте), "
            "и обязательно перечисли все `[ПРИМЕР]`-карточки в разделе «Что перепроверить до старта» в `===FACILITATOR_SCRIPT===` (удалить до начала или использовать как образец).\n"
            "4. **Стартовые стикеры и табу-темы**: стартовые стикеры не должны нарушать табу из диалога. Если какой-то стартовый стикер находится на границе табу-темы, "
            "он обязательно должен быть разобран в `===FACILITATOR_SCRIPT===` с подсказкой ведущему, как направить обсуждение только в зону контроля команды. Лишних стикеров, отсутствующих в скрипте, быть не должно.\n"
            "5. **Реплики без предвосхищения итогов**: в «Что говорить (дословно)» ЗАПРЕЩЕНО заранее придумывать итоги голосования или интерпретации до голосования "
            "(например, нельзя писать «Вижу, что чаще всего голосуют за...» до факта голосования). Используй нейтральную формулировку по факту: «Вот что набрало больше всего голосов — давайте разберём без оценок».\n"
            "6. **Единая терминология**: названия фреймов, колонок, зон, цвет стикеров и формат Action Items (например, везде `карточки «Кто / Что / Срок»`, а не в одном месте «строки», а в другом «карточки») должны совпадать 1-в-1.\n\n"
            "ФОРМАТ ВЫВОДА (строго соблюдай маркеры, без лишних предисловий до первого маркера):\n"
            "===BOARD_SPEC===\n"
            '{"total_minutes": 60, "frames": [{"index": 1, "title": "Название фрейма", "minutes": 5, "dot_voting": null, "example_cards": []}], "action_item_term": "карточки «Кто / Что / Срок»"}\n'
            "===MIRO_PROMPT===\n"
            "<готовый промт для создания доски в Miro>\n"
            "===FACILITATOR_SCRIPT===\n"
            "# Инструкция для фасилитатора\n"
            "## 1. Паспорт сессии\n"
            "## 2. Доска Miro и опора на шаблоны\n"
            "## 3. Пошаговый сценарий\n"
            "(Для каждого фрейма: **Тайминг**: `00:00 – 00:05 (5 мин)`, **Фрейм на доске**, **Что делать**, **Что говорить (дословно)**)\n"
            "## 4. Что перепроверить до старта\n"
            "(Обязательно включи: ручную настройку голосов в dot-voting и проверку/удаление `[ПРИМЕР]`-карточек на доске)"
        )
        user = (
            f"Контекст подготовки ретроспективы:\n{dialogue_summary or 'Спринт-ретроспектива на 60 минут онлайн.'}\n\n"
            f"Подобранные доски Miro:\n{boards_info}"
        )
        raw = await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
        )
        board_spec = parse_board_spec(raw)
        miro_prompt, script_md = parse_artifacts_bundle(raw)
        if not miro_prompt or not script_md:
            if not miro_prompt:
                miro_prompt = await self.generate_miro_build_prompt(history, boards)
            if not script_md:
                script_md = await self.generate_facilitator_script(
                    history, boards, miro_prompt=miro_prompt
                )

        issues = validate_artifacts_consistency(board_spec, miro_prompt, script_md)
        if issues:
            spec_text = (
                json.dumps(board_spec, ensure_ascii=False, indent=2)
                if board_spec
                else "Не задан"
            )
            repair_system = (
                "Ты — строгий редактор-верификатор. Исправь расхождения между промтом доски Miro и инструкцией фасилитатора.\n"
                "Верни ТОЛЬКО исправленные блоки `===MIRO_PROMPT===` и `===FACILITATOR_SCRIPT===`, устранив все перечисленные ошибки."
            )
            repair_user = (
                f"Эталонный паспорт доски (BOARD_SPEC):\n{spec_text}\n\n"
                f"Найденные расхождения:\n- " + "\n- ".join(issues) + "\n\n"
                f"===MIRO_PROMPT===\n{miro_prompt}\n\n"
                f"===FACILITATOR_SCRIPT===\n{script_md}"
            )
            repaired_raw = await self.llm.chat(
                [
                    {"role": "system", "content": repair_system},
                    {"role": "user", "content": repair_user},
                ],
                temperature=0.2,
            )
            rep_miro, rep_script = parse_artifacts_bundle(repaired_raw)
            if rep_miro and rep_script:
                miro_prompt, script_md = rep_miro, rep_script
                issues = validate_artifacts_consistency(board_spec, miro_prompt, script_md)

        return {
            "miro_prompt": miro_prompt,
            "facilitator_script": script_md,
            "board_spec": board_spec,
            "consistency_issues": issues,
        }


BUNDLE_SPEC_RE = re.compile(
    r"===BOARD_SPEC===\s*(.*?)(?====MIRO_PROMPT===|\Z)",
    re.DOTALL,
)
BUNDLE_MIRO_RE = re.compile(
    r"===MIRO_PROMPT===\s*(.*?)(?====FACILITATOR_SCRIPT===|\Z)",
    re.DOTALL,
)
BUNDLE_SCRIPT_RE = re.compile(
    r"===FACILITATOR_SCRIPT===\s*(.*)\Z",
    re.DOTALL,
)
STEP_TIMING_RE = re.compile(
    r"(\d{2}:\d{2})\s*[–—-]\s*(\d{2}:\d{2})\s*\((\d+)\s*мин\)"
)


def parse_board_spec(raw_text: str) -> dict[str, Any] | None:
    """Извлекает JSON-паспорт доски из блока ===BOARD_SPEC===."""
    match = BUNDLE_SPEC_RE.search(raw_text)
    if not match:
        return None
    raw_json = match.group(1).strip()
    raw_json = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.IGNORECASE
    ).strip()
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def parse_artifacts_bundle(raw_text: str) -> tuple[str, str]:
    """Извлекает (miro_prompt, facilitator_script) из единого ответа LLM."""
    miro_match = BUNDLE_MIRO_RE.search(raw_text)
    script_match = BUNDLE_SCRIPT_RE.search(raw_text)
    miro_prompt = miro_match.group(1).strip() if miro_match else ""
    script_md = script_match.group(1).strip() if script_match else ""
    return miro_prompt, script_md


def _mmss_to_minutes(mmss: str) -> int:
    parts = mmss.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def validate_artifacts_consistency(
    board_spec: dict[str, Any] | None,
    miro_prompt: str,
    facilitator_script: str,
) -> list[str]:
    """
    Детерминированная проверка связности между BOARD_SPEC, MIRO_PROMPT и FACILITATOR_SCRIPT.
    Возвращает список найденных расхождений (пустой список = всё согласовано).
    """
    issues: list[str] = []
    miro_lower = miro_prompt.lower()
    script_lower = facilitator_script.lower()

    # 1. Проверка таймингов по BOARD_SPEC
    if board_spec and isinstance(board_spec.get("frames"), list) and board_spec["frames"]:
        frames = board_spec["frames"]
        frame_minutes: list[int] = []
        for idx, frame in enumerate(frames, start=1):
            m = frame.get("minutes")
            if isinstance(m, int) and m > 0:
                frame_minutes.append(m)
            else:
                issues.append(f"Во фрейме {idx} BOARD_SPEC не указана корректная длительность в минутах.")

        total_minutes = board_spec.get("total_minutes")
        if isinstance(total_minutes, int) and frame_minutes and sum(frame_minutes) != total_minutes:
            issues.append(
                f"Сумма минут по фреймам ({sum(frame_minutes)}) не равна total_minutes ({total_minutes})."
            )

        # Проверяем шаги тайминга в скрипте
        step_matches = STEP_TIMING_RE.findall(facilitator_script)
        if step_matches and frame_minutes:
            script_minutes = [int(m) for _, _, m in step_matches]
            if script_minutes != frame_minutes:
                issues.append(
                    f"Тайминг шагов в инструкции ({script_minutes}) не совпадает с BOARD_SPEC ({frame_minutes})."
                )
            expected_start = 0
            for start_s, end_s, dur_s in step_matches:
                start_m = _mmss_to_minutes(start_s)
                end_m = _mmss_to_minutes(end_s)
                dur_m = int(dur_s)
                if start_m != expected_start or end_m != start_m + dur_m:
                    issues.append(
                        f"Непрерывность тайминга нарушена в интервале {start_s} – {end_s} ({dur_m} мин)."
                    )
                    break
                expected_start = end_m

        # Проверяем, что минуты каждого фрейма отражены в промте доски
        for idx, m in enumerate(frame_minutes, start=1):
            if f"{m} мин" not in miro_lower and f"{m}мин" not in miro_lower:
                issues.append(
                    f"В промте Miro не найдено время фрейма {idx} ({m} мин)."
                )

    # 2. Dot-voting: не должно быть «уже настроен», должна быть ручная настройка
    if "dot-voting" in miro_lower or "голосован" in miro_lower:
        if any(bad in miro_lower or bad in script_lower for bad in ("настроен:", "уже настроен", "виджет настроен")):
            issues.append(
                "Указано, что dot-voting уже настроен; нужно явно писать, что голоса выставляются вручную при запуске."
            )
        if "вручную" not in script_lower:
            issues.append(
                "В инструкции фасилитатора не указано, что количество голосов в dot-voting выставляется вручную при запуске."
            )

    # 3. Демо-карточки [ПРИМЕР]
    has_examples = "[пример]" in miro_lower or (
        board_spec is not None
        and any(f.get("example_cards") for f in board_spec.get("frames", []))
    )
    if has_examples and "пример" not in script_lower:
        issues.append(
            "В промте есть демо-карточки [ПРИМЕР], но в инструкции фасилитатора нет упоминания о них в чек-листе до старта."
        )

    # 4. Запрет на заранее предрешённые итоги голосования
    if "чаще всего голосуют за" in script_lower:
        issues.append(
            "В инструкции найдена заранее заданная интерпретация итогов до голосования («чаще всего голосуют за»)."
        )

    return issues


