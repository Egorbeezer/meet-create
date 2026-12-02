"""
Тестовый скрипт Этапа 3: проверяет связку RetroFacilitator + RAG + Ollama (qwen2.5:3b).
"""

import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from agent.facilitator import RetroFacilitator  # noqa: E402


async def main() -> None:
    agent = RetroFacilitator()
    user_msg = (
        "Привет! У нас команда разработки (6 человек, делаем B2B SaaS). "
        "Спринты называем спринтами, задачи — тикетами. "
        "Команда устала после тяжёлого релиза, хотим спокойную ретро на 60 минут онлайн."
    )
    print("Пользователь:", user_msg)
    print("\n--- Поиск RAG и генерация ответа (streaming) ---\n")
    boards, stream = await agent.reply_stream(history=[], user_message=user_msg, top_k=4)
    print("RAG нашёл доски:")
    for b in boards:
        print(f"  - [{b['similarity']:.3f}] {b['title']} -> {b['miro_url']}")
    print("\nОтвет фасилитатора:\n")
    async for chunk in stream:
        print(chunk, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    asyncio.run(main())
