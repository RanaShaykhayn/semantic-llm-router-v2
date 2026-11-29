import sqlite3
from types import SimpleNamespace

import pytest
from google import genai

import src.database as database
from src.config import REFERENCE_COMPLEX, REFERENCE_GREETINGS


class FakeModels:
    def embed_content(self, model, contents):
        if contents in REFERENCE_COMPLEX:
            values = [1.0, 0.0, 0.0]
        elif contents in REFERENCE_GREETINGS:
            values = [0.0, 1.0, 0.0]
        else:
            values = [0.0, 0.0, 1.0]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=values)])

    def generate_content(self, model, contents):
        text = "fake answer"
        if "What should you do?" in contents:
            text = "FINAL_ANSWER" if "- Used Router" in contents else "USE_ROUTER"
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5)
        return SimpleNamespace(text=text, usage_metadata=usage)


class FakeClient:
    def __init__(self, *args, **kwargs):
        self.models = FakeModels()


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    monkeypatch.setattr(genai, "Client", FakeClient)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    db_file = tmp_path / "router_test.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(database.schema_path.read_text(encoding="utf-8"))
    conn.commit()
    conn.close()
    monkeypatch.setattr(database, "db_path", db_file)
    return db_file