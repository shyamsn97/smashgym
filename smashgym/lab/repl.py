"""Generic chat agent that acts through fenced Python REPL blocks."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import multiprocessing
import os
import re
import traceback
from pathlib import Path
from typing import Any

import httpx

from smashgym.lab.agents import ChatClient
from smashgym.lab.schemas import utc_now
from smashgym.lab.service import LabService

REPL_BLOCK = re.compile(r"```repl[ \t]*\r?\n(.*?)```", re.DOTALL)
MAX_BLOCK_BYTES = 100_000
MAX_OUTPUT_CHARS = 40_000


def extract_repl_blocks(text: str) -> list[str]:
    return [match.strip() for match in REPL_BLOCK.findall(text)]


class OpenAIChatClient:
    """Small `/chat/completions` client without a provider SDK dependency."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 300.0,
    ):
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout = timeout
        self.headers = dict(headers or {})
        if api_key:
            self.headers.setdefault("Authorization", f"Bearer {api_key}")

    def complete(self, messages: list[dict[str, str]]) -> str:
        response = httpx.post(
            self.url,
            headers=self.headers,
            json={"model": self.model, "messages": messages},
            timeout=self.timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            )
        return content or ""


class ScriptedChatClient:
    def __init__(self, replies: list[str]):
        self.replies = iter(replies)
        self.messages: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(list(messages))
        return next(self.replies)


class _LabProxy:
    def __init__(self, connection):
        self._connection = connection

    def _call(self, method: str, *args, **kwargs):
        self._connection.send(
            {"type": "lab_call", "method": method, "args": args, "kwargs": kwargs}
        )
        response = self._connection.recv()
        if response["ok"]:
            return response["value"]
        raise RuntimeError(response["error"])

    def evaluate(
        self,
        bot: str = "bot.py",
        opponent: str = "seed",
        games: int = 1,
        label: str | None = None,
    ):
        return self._call("evaluate", bot, opponent, games, label)

    def inspect_replay(
        self,
        replay_id: str,
        detail: str = "summary",
        event_type: str | None = None,
        limit: int = 50,
    ):
        return self._call("inspect_replay", replay_id, detail, event_type, limit)

    def get_statistics(self, replay_ids: list[str]):
        return self._call("get_statistics", replay_ids)

    def get_budget(self):
        return self._call("get_budget")

    def submit(self, bot: str = "bot.py"):
        return self._call("submit", bot)


def _execute_python(code: str, namespace: dict[str, Any]) -> str:
    output = io.StringIO()
    value: Any = None
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        tree = ast.parse(code, mode="exec")
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            expression = ast.Expression(tree.body.pop().value)
            if tree.body:
                exec(compile(tree, "<repl>", "exec"), namespace, namespace)
            value = eval(compile(expression, "<repl>", "eval"), namespace, namespace)
        else:
            exec(compile(tree, "<repl>", "exec"), namespace, namespace)
    rendered = output.getvalue()
    if value is not None:
        rendered += repr(value) + "\n"
    return rendered or "(completed with no output)"


def _worker(connection, workspace: str, secret_env_names: tuple[str, ...]) -> None:
    for name in secret_env_names:
        os.environ.pop(name, None)
    os.chdir(workspace)
    namespace: dict[str, Any] = {
        "__name__": "__smashlab_repl__",
        "lab": _LabProxy(connection),
        "workspace": Path(workspace),
    }
    while True:
        request = connection.recv()
        if request.get("type") == "close":
            return
        try:
            result = _execute_python(request["code"], namespace)
            connection.send({"type": "result", "ok": True, "output": result})
        except BaseException:
            connection.send(
                {
                    "type": "result",
                    "ok": False,
                    "output": traceback.format_exc(),
                }
            )


class PersistentPythonRepl:
    def __init__(
        self,
        workspace: Path,
        service: LabService,
        execution_timeout: float = 30.0,
        secret_env_names: tuple[str, ...] = (),
    ):
        self.workspace = workspace
        self.service = service
        self.execution_timeout = execution_timeout
        self.secret_env_names = tuple(
            {
                "SMASHGYM_URL",
                "SMASHGYM_MATCH_TOKEN",
                *secret_env_names,
            }
        )
        self._process = None
        self._connection = None
        self._start()

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self._process = context.Process(
            target=_worker,
            args=(child, str(self.workspace), self.secret_env_names),
            daemon=True,
        )
        self._process.start()
        child.close()
        self._connection = parent

    def execute(self, code: str) -> dict[str, Any]:
        if len(code.encode()) > MAX_BLOCK_BYTES:
            return {"ok": False, "output": "REPL block exceeds size limit"}
        if not self._process or not self._process.is_alive():
            self._start()
        try:
            self._connection.send({"type": "execute", "code": code})
        except (BrokenPipeError, EOFError):
            self._process = None
            return {"ok": False, "output": "REPL worker exited before execution"}
        while self._connection.poll(self.execution_timeout):
            try:
                message = self._connection.recv()
            except EOFError:
                self._process = None
                return {"ok": False, "output": "REPL worker exited unexpectedly"}
            if message["type"] == "lab_call":
                method = message["method"]
                try:
                    if method not in {
                        "evaluate",
                        "inspect_replay",
                        "get_statistics",
                        "get_budget",
                        "submit",
                    }:
                        raise ValueError(f"unknown lab method: {method}")
                    value = getattr(self.service, method)(
                        *message["args"], **message["kwargs"]
                    )
                    self._connection.send({"ok": True, "value": value})
                except Exception as error:
                    self._connection.send(
                        {
                            "ok": False,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                continue
            output = message["output"]
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + "\n... output truncated"
            return {"ok": message["ok"], "output": output}
        self._process.kill()
        self._process.join()
        self._process = None
        return {
            "ok": False,
            "output": f"REPL execution exceeded {self.execution_timeout:g}s",
        }

    def close(self) -> None:
        if not self._process:
            return
        if self._process.is_alive():
            try:
                self._connection.send({"type": "close"})
                self._process.join(1.0)
            except (BrokenPipeError, EOFError):
                pass
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ReplResearchAgent:
    def __init__(
        self,
        client: ChatClient,
        service: LabService,
        transcript_path: Path,
        max_turns: int = 100,
        execution_timeout: float = 30.0,
        secret_env_names: tuple[str, ...] = (),
    ):
        self.client = client
        self.service = service
        self.transcript_path = transcript_path
        self.max_turns = max_turns
        self.execution_timeout = execution_timeout
        self.secret_env_names = secret_env_names

    def _log(self, role: str, content: str) -> None:
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        with self.transcript_path.open("a") as file:
            file.write(
                json.dumps({"timestamp": utc_now(), "role": role, "content": content})
                + "\n"
            )

    def _messages(self, prompt: str) -> list[dict[str, str]]:
        if self.transcript_path.is_file():
            messages = []
            for line in self.transcript_path.read_text().splitlines():
                record = json.loads(line)
                if record.get("role") in {"system", "user", "assistant"}:
                    messages.append(
                        {"role": record["role"], "content": record["content"]}
                    )
            if messages:
                return messages
        self._log("system", prompt)
        return [{"role": "system", "content": prompt}]

    def run(self, prompt: str) -> dict[str, Any]:
        messages = self._messages(prompt)
        with PersistentPythonRepl(
            self.service.paths.workspace,
            self.service,
            execution_timeout=self.execution_timeout,
            secret_env_names=self.secret_env_names,
        ) as repl:
            for turn in range(1, self.max_turns + 1):
                try:
                    answer = self.client.complete(messages)
                except Exception as error:
                    failure = f"{type(error).__name__}: {error}"
                    self._log("error", failure)
                    return {
                        "status": "chat_error",
                        "turns": turn - 1,
                        "error": failure,
                    }
                messages.append({"role": "assistant", "content": answer})
                self._log("assistant", answer)
                blocks = extract_repl_blocks(answer)
                if not blocks:
                    feedback = (
                        "No complete ```repl``` block was found. Continue your "
                        "research with a Python REPL block, or call "
                        "`lab.submit('bot.py')` in one."
                    )
                else:
                    outcomes = []
                    for index, block in enumerate(blocks, 1):
                        result = repl.execute(block)
                        outcomes.append(
                            f"REPL block {index} ({'ok' if result['ok'] else 'error'}):\n"
                            f"{result['output']}"
                        )
                        if self.service.submitted:
                            break
                    feedback = "\n\n".join(outcomes)
                messages.append({"role": "user", "content": feedback})
                self._log("user", feedback)
                if self.service.submitted:
                    return {
                        "status": "submitted",
                        "turns": turn,
                        "submission": self.service.status()["submission"],
                    }
        return {"status": "max_turns", "turns": self.max_turns}
