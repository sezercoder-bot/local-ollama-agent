from pathlib import Path
import sqlite3
import tempfile
import unittest
from chat_history import ChatHistoryStore
from history_search import find


class Search(unittest.TestCase):
    def test_literal_and_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history #1.db"
            store = ChatHistoryStore(path)
            key = store.create_conversation()
            store.add_message(key, "user", "gizli %100")
            store.add_message(key, "assistant", "gizli " + "a" * 200)
            self.assertEqual(find(path, "%")[0]["role"], "user")
            self.assertNotIn("gizli", str(find(path, "gizli")))
            self.assertEqual(find(path, "gizli", limit=1)[0]["role"], "assistant")
            self.assertEqual(len(find(path, "gizli", "assistant", preview=True)[0]["excerpt"]), 120)
            self.assertEqual(find(path, "' OR 1=1"), [])

    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.db"
            with self.assertRaises(sqlite3.Error):
                find(path, "test")
            self.assertFalse(path.exists())
