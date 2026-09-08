import pytest

pytest.importorskip("mcp")

import smashgym.lab.mcp as lab_mcp  # noqa: E402


def test_mcp_facade_registers_only_primitive_lab_tools(monkeypatch):
    registered = []

    class FakeMCP:
        def __init__(self, name):
            assert name == "SmashLab"

        def tool(self):
            def register(function):
                registered.append(function.__name__)
                return function

            return register

        def run(self):
            pass

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP", FakeMCP)
    monkeypatch.setattr(lab_mcp, "service_from_env", lambda: object())
    lab_mcp.main()
    assert registered == [
        "evaluate",
        "inspect_replay",
        "get_statistics",
        "get_budget",
        "submit",
    ]
