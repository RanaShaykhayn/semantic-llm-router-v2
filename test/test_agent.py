from src.agent import ReActAgent


def test_agent():
    agent = ReActAgent()
    result = agent.run("How many days of annual leave do I have?")
    assert result == "fake answer"