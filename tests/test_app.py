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


if __name__ == "__main__":
    unittest.main()
