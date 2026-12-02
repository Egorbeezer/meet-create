"""
Скрипт сборки векторного индекса и проверки качества поиска (RAG Evaluation).
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from rag.vector_store import BoardVectorStore  # noqa: E402


def main() -> None:
    print("Инициализация модели эмбеддингов и ChromaDB...")
    store = BoardVectorStore()
    count = store.build_index()
    print(f"Проиндексировано шаблонов в ChromaDB: {count}\n")

    test_queries = [
        "Команда устала и выгорела после сложного релиза, нужен спокойный и бережный формат",
        "В команде есть скрытое напряжение и невысказанные проблемы, нужно безопасно их обсудить",
        "Новая команда только запускается, нужно познакомиться и договориться о правилах",
        "Хотим игровую ретроспективу для поднятия энергии в конце спринта",
        "Нужно подвести итоги года с командой",
    ]

    for q in test_queries:
        print(f"=== Запрос: {q} ===")
        hits = store.search(q, top_k=3)
        for i, h in enumerate(hits, 1):
            print(
                f"  {i}. [{h['similarity']:.3f}] {h['title']} "
                f"(теги: {h['tags']}) -> {h['miro_url']}"
            )
        print()


if __name__ == "__main__":
    main()
