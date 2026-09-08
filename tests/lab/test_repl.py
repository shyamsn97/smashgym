from smashgym.lab.evaluator import FakeMatchBackend
from smashgym.lab.repl import (
    OpenAIChatClient,
    PersistentPythonRepl,
    ReplResearchAgent,
    ScriptedChatClient,
    extract_repl_blocks,
)
from smashgym.lab.schemas import RunConfig
from smashgym.lab.service import LabService
from smashgym.lab.store import RunStore
from smashgym.lab.workspace import create_workspace


def make_service(tmp_path):
    paths = create_workspace(tmp_path / "run")
    store = RunStore.create(paths, RunConfig(run_id="test", games_total=4))
    return LabService(paths, store, FakeMatchBackend())


def test_extracts_complete_repl_blocks_in_order():
    text = "one\n```repl\nx = 1\n```\ntwo\n```repl\nx + 2\n```"
    assert extract_repl_blocks(text) == ["x = 1", "x + 2"]
    assert extract_repl_blocks("```repl\nunfinished") == []


def test_openai_chat_client_uses_compatible_endpoint(monkeypatch):
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "reply"}}]}

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return Response()

    monkeypatch.setattr("smashgym.lab.repl.httpx.post", post)
    client = OpenAIChatClient("https://chat.example/v1", "model", api_key="secret")
    assert client.complete([{"role": "user", "content": "hello"}]) == "reply"
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer secret"


def test_python_repl_preserves_state_and_renders_last_expression(tmp_path):
    service = make_service(tmp_path)
    with PersistentPythonRepl(service.paths.workspace, service) as repl:
        assert repl.execute("x = 40")["ok"]
        result = repl.execute("print('answer')\nx + 2")
    assert result["ok"]
    assert "answer" in result["output"]
    assert "42" in result["output"]


def test_python_repl_scrubs_backend_secrets_and_times_out(tmp_path, monkeypatch):
    monkeypatch.setenv("SMASHGYM_MATCH_TOKEN", "secret")
    service = make_service(tmp_path)
    with PersistentPythonRepl(
        service.paths.workspace, service, execution_timeout=5
    ) as repl:
        secret = repl.execute(
            "import os\nprint(os.environ.get('SMASHGYM_MATCH_TOKEN'))"
        )
        repl.execution_timeout = 0.5
        timed_out = repl.execute("while True:\n    pass")
    assert "None" in secret["output"]
    assert timed_out["ok"] is False
    assert "exceeded" in timed_out["output"]


def test_repl_agent_runs_edit_evaluate_submit_end_to_end(tmp_path):
    service = make_service(tmp_path)
    reply = """I will create and evaluate a candidate.
```repl
path = workspace / "bot.py"
path.write_text(path.read_text().replace("SeedAgent", "CandidateAgent"))
trial = lab.evaluate("bot.py", opponent="seed", games=2)
print(trial)
lab.submit("bot.py")
```"""
    client = ScriptedChatClient([reply])
    agent = ReplResearchAgent(client, service, service.paths.transcript)
    result = agent.run("research")
    assert result["status"] == "submitted"
    assert service.status()["budget"]["games_used"] == 2
    assert service.paths.transcript.is_file()
