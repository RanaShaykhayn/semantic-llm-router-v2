import sqlite3

from src.router_architecture import SemanticLLMRouter


def test_error_logging(temp_db):
    router = SemanticLLMRouter()
    router.execute_routing("What is 2+2?")

    conn = sqlite3.connect(temp_db)
    row = conn.execute(
        "SELECT predicted_route, error_message FROM query_logs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()

    assert row == ("gemini-2.5-flash", None)


def test_generation_error_is_logged(temp_db, monkeypatch):
    router = SemanticLLMRouter()

    def broken_generate(model, contents):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(router.client.models, "generate_content", broken_generate)
    result = router.execute_routing("What is 2+2?")

    conn = sqlite3.connect(temp_db)
    row = conn.execute(
        "SELECT predicted_route, error_message FROM query_logs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()

    assert result["route"] == "Fallback"
    assert row == ("Fallback", "simulated failure")