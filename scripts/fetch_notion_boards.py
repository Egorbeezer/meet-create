"""
Этап 1 (ETL): Извлечение базы шаблонов Miro-досок из публичной страницы Notion.

Почему мы делаем это отдельным скриптом:
1. Воспроизводимость: базу Notion можно обновить в любой момент одной командой.
2. Разделение ответственности (ETL отдельно от RAG и веб-сервера):
   веб-сервис не зависит от доступности Notion API при каждом запросе пользователя.
3. Динамическое определение схемы: скрипт сам находит collection_id, view_id и названия
   полей из API Notion, а не полагается на хрупкие захардкоженные ключи.
"""

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

NOTION_URL = (
    "https://dariagile.notion.site/"
    "8588c91f08014c7a999d13b0d46d5b91?v=1aff26374a67428e9ce7d2eac1f1f90a"
)
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data" / "boards.json"


def _to_uuid(hex32: str) -> str:
    """Преобразует 32-символьный hex ID из URL Notion в стандартный UUID с дефисами."""
    h = hex32.replace("-", "")
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; RetroAIService/1.0)",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_plain_text(prop_value: Any) -> str:
    """Извлекает чистый текст из Notion rich-text структуры вида [['текст', ...]]."""
    if not prop_value or not isinstance(prop_value, list):
        return ""
    parts: list[str] = []
    for chunk in prop_value:
        if isinstance(chunk, list) and chunk:
            parts.append(str(chunk[0]))
    return "".join(parts).strip()


def fetch_boards(notion_url: str = NOTION_URL) -> list[dict[str, Any]]:
    # Извлекаем домен и pageId из URL
    match = re.search(r"https://([^/]+)/([0-9a-f]{32})", notion_url)
    if not match:
        raise ValueError(f"Не удалось извлечь pageId из URL: {notion_url}")

    host, raw_page_id = match.group(1), match.group(2)
    page_id = _to_uuid(raw_page_id)
    api_base = f"https://{host}/api/v3"

    # Шаг 1: Загружаем метаданные страницы, чтобы узнать collection_id, view_id, space_id и схему колонок
    chunk_data = _post_json(
        f"{api_base}/loadPageChunk",
        {
            "pageId": page_id,
            "limit": 50,
            "cursor": {"stack": []},
            "chunkNumber": 0,
            "verticalColumns": False,
        },
    )
    record_map = chunk_data["recordMap"]
    col_id = next(iter(record_map["collection"]))
    view_id = next(iter(record_map["collection_view"]))
    col_entry = record_map["collection"][col_id]
    space_id = col_entry["spaceId"]
    schema: dict[str, dict[str, Any]] = col_entry["value"]["value"]["schema"]

    # Сопоставляем человекочитаемые имена колонок с внутренними ID Notion
    field_map: dict[str, str] = {}
    for prop_id, meta in schema.items():
        name = meta.get("name", "")
        if prop_id == "title" or meta.get("type") == "title":
            field_map["title"] = prop_id
        elif "Теги" in name:
            field_map["tags"] = prop_id
        elif "Ссылка на доску" in name:
            field_map["miro_url"] = prop_id
        elif "бэкап" in name.lower():
            field_map["backup_url"] = prop_id
        elif "Предпросмотр" in name:
            field_map["preview"] = prop_id

    # Шаг 2: Запрашиваем все строки коллекции (до 500 записей)
    query_data = _post_json(
        f"{api_base}/queryCollection",
        {
            "collection": {"id": col_id, "spaceId": space_id},
            "collectionView": {"id": view_id, "spaceId": space_id},
            "loader": {
                "type": "reducer",
                "reducers": {
                    "collection_group_results": {"type": "results", "limit": 500}
                },
                "searchQuery": "",
                "userTimeZone": "UTC",
            },
        },
    )

    block_ids: list[str] = (
        query_data.get("result", {})
        .get("reducerResults", {})
        .get("collection_group_results", {})
        .get("blockIds", [])
    )
    blocks = query_data.get("recordMap", {}).get("block", {})

    boards: list[dict[str, Any]] = []
    for bid in block_ids:
        block_wrap = blocks.get(bid, {}).get("value", {})
        block = block_wrap.get("value", block_wrap)
        props = block.get("properties", {})

        title = _extract_plain_text(props.get(field_map.get("title", "title")))
        if not title:
            continue

        tags_raw = _extract_plain_text(props.get(field_map.get("tags", "")))
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

        miro_url = _extract_plain_text(props.get(field_map.get("miro_url", "")))
        backup_url = _extract_plain_text(props.get(field_map.get("backup_url", "")))

        # Для файла предпросмотра Notion хранит [имя_файла, [['a', url]]]
        preview_url = ""
        preview_raw = props.get(field_map.get("preview", ""))
        if isinstance(preview_raw, list) and preview_raw:
            first = preview_raw[0]
            if isinstance(first, list) and len(first) > 1 and isinstance(first[1], list):
                for mark in first[1]:
                    if isinstance(mark, list) and len(mark) > 1 and mark[0] == "a":
                        preview_url = mark[1]
                        break

        boards.append(
            {
                "id": bid,
                "title": title,
                "tags": tags,
                "miro_url": miro_url,
                "backup_url": backup_url,
                "preview_url": preview_url,
                "notion_page_url": f"https://dariagile.notion.site/{bid.replace('-', '')}",
                "has_body_content": bool(block.get("content")),
            }
        )

    return boards


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    boards = fetch_boards()
    OUTPUT_PATH.write_text(
        json.dumps(boards, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    all_tags: dict[str, int] = {}
    with_content = sum(1 for b in boards if b["has_body_content"])
    for b in boards:
        for t in b["tags"]:
            all_tags[t] = all_tags.get(t, 0) + 1

    print(f"Сохранено шаблонов: {len(boards)} -> {OUTPUT_PATH}")
    print(f"Страниц с внутренним текстом (content): {with_content}")
    print("Статистика по тегам:")
    for tag, cnt in sorted(all_tags.items(), key=lambda x: -x[1]):
        print(f"  - {tag}: {cnt}")


if __name__ == "__main__":
    main()
