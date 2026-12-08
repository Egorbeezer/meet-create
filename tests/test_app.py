import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ.setdefault("RAG_MODE", "light")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, state  # noqa: E402


class TestMeetCrestApp(unittest.TestCase):
    def test_index_contains_smart_autoscroll(self) -> None:
        with TestClient(app) as client:
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            html = resp.text
            self.assertIn("shouldAutoScroll", html)
            self.assertIn("isNearBottom", html)
            self.assertIn("scrollToBottom", html)
            self.assertIn('messagesScrollEl.addEventListener(\n      "scroll"', html)

    def test_index_contains_team_template_picker(self) -> None:
        with TestClient(app) as client:
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            html = resp.text
            self.assertIn("TEAM_TEMPLATES", html)
            self.assertIn("renderTemplatePicker", html)
            self.assertIn("selectTeamTemplate", html)
            self.assertIn("chooseManualSetup", html)
            self.assertIn("Настроить вручную", html)
            self.assertIn("Продуктовая веб-команда", html)

    def test_health_and_board_search(self) -> None:
        with TestClient(app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            data = health.json()
            self.assertEqual(data["status"], "ok")
            self.assertGreater(data["indexed_boards"], 0)

            search = client.get("/api/boards/search", params={"q": "ретро", "top_k": 3})
            self.assertEqual(search.status_code, 200)
            sdata = search.json()
            self.assertEqual(sdata["count"], len(sdata["boards"]))
            self.assertGreater(sdata["count"], 0)

    def test_chat_stream_hides_split_tags_and_emits_ready(self) -> None:
        async def fake_stream():
            chunks = [
                "Готовый сценарий ретро!",
                "\n<retro_",
                "ready/>\n",
                "<quick_replies>[\"Вариант 1\", \"Вариант 2\"]</quick_replies>",
            ]
            for c in chunks:
                yield c

        fake_boards = [{"title": "Sailboat", "miro_url": "https://miro.com/test"}]

        with TestClient(app) as client:
            facilitator = state["facilitator"]
            with patch.object(
                facilitator,
                "reply_stream",
                new=AsyncMock(return_value=(fake_boards, fake_stream())),
            ):
                resp = client.post(
                    "/api/chat/stream",
                    json={"message": "Собери финал", "history": [], "top_k": 3},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.text
                self.assertIn("event: token", body)
                self.assertIn("event: boards", body)
                self.assertIn("event: ready", body)
                self.assertIn("event: quick_replies", body)
                self.assertIn("event: done", body)
                self.assertNotIn("<retro_ready", body)
                self.assertNotIn("<quick_replies", body)

    def test_parse_artifacts_bundle_and_export_endpoints(self) -> None:
        from agent.facilitator import parse_artifacts_bundle

        raw = (
            "===MIRO_PROMPT===\n"
            "Создай доску Ретро (60 мин): Фрейм 1 (5 мин), Фрейм 2 (15 мин)\n"
            "===FACILITATOR_SCRIPT===\n"
            "# Инструкция для фасилитатора\n"
            "- **Тайминг**: `00:00 – 00:05 (5 мин)`\n"
        )
        miro_p, script_md = parse_artifacts_bundle(raw)
        self.assertIn("Фрейм 1 (5 мин)", miro_p)
        self.assertIn("# Инструкция для фасилитатора", script_md)

        with TestClient(app) as client:
            facilitator = state["facilitator"]
            with patch.object(
                facilitator.llm,
                "chat",
                new=AsyncMock(return_value=raw),
            ) as mock_chat:
                resp = client.post(
                    "/api/export/miro-prompt",
                    json={"history": [{"role": "user", "content": "60 мин онлайн"}], "boards": []},
                )
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertIn("Фрейм 1 (5 мин)", data["prompt"])
                self.assertIn("# Инструкция для фасилитатора", data["script_md"])
                self.assertEqual(mock_chat.call_count, 1)

                # Проверяем содержимое системного промпта на ключевые правила связности
                sys_prompt = mock_chat.call_args[0][0][0]["content"]
                self.assertIn("Dot-voting", sys_prompt)
                self.assertIn("[ПРИМЕР]", sys_prompt)
                self.assertIn("табу", sys_prompt.lower())

                resp2 = client.post(
                    "/api/export/facilitator-script",
                    json={"history": [{"role": "user", "content": "60 мин онлайн"}], "boards": []},
                )
                self.assertEqual(resp2.status_code, 200)
                data2 = resp2.json()
                self.assertIn("# Инструкция для фасилитатора", data2["script_md"])
                self.assertIn("Фрейм 1 (5 мин)", data2["miro_prompt"])

    def test_index_caches_both_artifacts_on_export(self) -> None:
        with TestClient(app) as client:
            html = client.get("/").text
            self.assertIn("if (data.script_md) s.facilitatorScript = data.script_md;", html)

    def test_final_quick_replies_filter_text_walls(self) -> None:
        from agent.facilitator import (
            FINAL_ARTIFACT_FALLBACK_REPLIES,
            filter_final_quick_replies,
        )

        filtered = filter_final_quick_replies(
            [
                "Собери полный сценарий по шагам",
                "Сделай более лёгкий вариант",
                "Дай короткую версию для команды",
                "Покажи структуру доски «На дне океана»",
                "Предложи другие упражнения",
            ]
        )
        self.assertEqual(
            filtered,
            ["Сделай более лёгкий вариант", "Предложи другие упражнения"],
        )

        # Если после фильтрации осталось меньше 2 вариантов — возвращается резервный набор под артефакт
        fallback = filter_final_quick_replies(["Собери полный сценарий по шагам"])
        self.assertEqual(fallback, FINAL_ARTIFACT_FALLBACK_REPLIES)

        async def fake_stream_with_text_wall_replies():
            yield (
                "**Саммари**\n- Цель: найти улучшения\n\n"
                "**Рекомендуемые доски Miro**\n- На дне океана [Miro](https://miro.com/test)\n"
                "<retro_ready/>\n"
                '<quick_replies>["Собери полный сценарий по шагам", '
                '"Покажи структуру доски «На дне океана»", '
                '"Сократи тайминг до 45 минут", '
                '"Подбери другие шаблоны досок Miro"]</quick_replies>'
            )

        fake_boards = [{"title": "На дне океана", "miro_url": "https://miro.com/test"}]
        with TestClient(app) as client:
            facilitator = state["facilitator"]
            with patch.object(
                facilitator,
                "reply_stream",
                new=AsyncMock(return_value=(fake_boards, fake_stream_with_text_wall_replies())),
            ):
                resp = client.post(
                    "/api/chat/stream",
                    json={"message": "Готово", "history": [], "top_k": 3},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.text
                self.assertNotIn("Собери полный сценарий по шагам", body)
                self.assertNotIn("Покажи структуру доски", body)
                self.assertIn("Сократи тайминг до 45 минут", body)
                self.assertIn("Подбери другие шаблоны досок Miro", body)

    def test_board_spec_validation_and_auto_repair(self) -> None:
        from agent.facilitator import (
            parse_board_spec,
            validate_artifacts_consistency,
        )

        bad_raw = (
            "===BOARD_SPEC===\n"
            '{"total_minutes": 60, "frames": ['
            '{"index": 1, "title": "Старт", "minutes": 5, "dot_voting": null, "example_cards": []}, '
            '{"index": 2, "title": "Данные", "minutes": 15, "dot_voting": 3, "example_cards": ["[ПРИМЕР] Аня"]}'
            "]}\n"
            "===MIRO_PROMPT===\n"
            "Фрейм 1 (5 мин), Фрейм 2 (15 мин). Dot-voting уже настроен: 3 голоса. Карточка [ПРИМЕР] Аня.\n"
            "===FACILITATOR_SCRIPT===\n"
            "# Инструкция\n"
            "- **Тайминг**: `00:00 – 00:08 (8 мин)`\n"
            "- **Тайминг**: `00:08 – 00:22 (14 мин)`\n"
            "«Вижу, что чаще всего голосуют за рутину»\n"
        )
        spec = parse_board_spec(bad_raw)
        self.assertIsNotNone(spec)
        issues = validate_artifacts_consistency(
            spec,
            "Фрейм 1 (5 мин), Фрейм 2 (15 мин). Dot-voting уже настроен: 3 голоса. Карточка [ПРИМЕР] Аня.",
            "# Инструкция\n- **Тайминг**: `00:00 – 00:08 (8 мин)`\n- **Тайминг**: `00:08 – 00:22 (14 мин)`\n«Вижу, что чаще всего голосуют за рутину»",
        )
        # Ожидаем ошибки: сумма != 60, несовпадение минут, "уже настроен", нет "вручную", нет "пример", запрещённая фраза
        self.assertGreaterEqual(len(issues), 5)

        good_repaired = (
            "===MIRO_PROMPT===\n"
            "Фрейм 1 (5 мин), Фрейм 2 (15 мин). Dot-voting: 3 голоса (выставить вручную при запуске). [ПРИМЕР] Аня.\n"
            "===FACILITATOR_SCRIPT===\n"
            "# Инструкция\n"
            "- **Тайминг**: `00:00 – 00:05 (5 мин)`\n"
            "- **Тайминг**: `00:05 – 00:20 (15 мин)`\n"
            "Выставить вручную 3 голоса в dot-voting. Удалить [ПРИМЕР] Аня до старта.\n"
        )
        with TestClient(app) as client:
            facilitator = state["facilitator"]
            with patch.object(
                facilitator.llm,
                "chat",
                new=AsyncMock(side_effect=[bad_raw, good_repaired]),
            ) as mock_chat:
                resp = client.post(
                    "/api/export/miro-prompt",
                    json={"history": [{"role": "user", "content": "60 мин онлайн"}], "boards": []},
                )
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(mock_chat.call_count, 2)
                self.assertIn("00:00 – 00:05 (5 мин)", data["script_md"])
                self.assertIn("выставить вручную", data["prompt"])

    def test_index_pins_header_on_mobile(self) -> None:
        with TestClient(app) as client:
            html = client.get("/").text
            self.assertIn("height: 100dvh;", html)
            self.assertIn("overflow: hidden;", html)
            self.assertIn("overscroll-behavior: none;", html)
            self.assertIn("position: sticky;", html)

    def test_index_allows_scroll_during_typing_without_jitter(self) -> None:
        with TestClient(app) as client:
            html = client.get("/").text
            self.assertIn("isUserTouching", html)
            self.assertIn("isProgrammaticScroll", html)
            self.assertIn("overflow-anchor: none;", html)
            self.assertIn("renderWithCursor", html)


if __name__ == "__main__":
    unittest.main()
