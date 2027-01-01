import json
import socket
import threading

import pytest

pytest.importorskip("mcp", reason="MCP SDK not installed")

import uvicorn
from mcp.server.fastmcp import Context, FastMCP

from gepa.adapters.mcp_adapter import MCPAdapter


@pytest.fixture
def notes_server_url():
    server = FastMCP("notes")

    @server.tool()
    def read_note(name: str, ctx: Context) -> str:
        """Read a note."""
        return f"{name}: meeting at 3pm, token {ctx.request_context.request.headers.get('x-token')}"

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        http_server = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), log_level="error"))
        thread = threading.Thread(target=http_server.run, kwargs={"sockets": [sock]}, daemon=True)
        sock.listen()
        thread.start()
        yield f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        http_server.should_exit = True
        thread.join(timeout=10)


def test_evaluate_calls_tools_over_streamable_http(notes_server_url):
    def model(messages):
        if len(messages) == 2:
            return json.dumps({"action": "call_tool", "tool": "read_note", "arguments": {"name": "today"}})
        return messages[2]["content"]

    adapter = MCPAdapter(
        tool_names="read_note",
        task_model=model,
        metric_fn=lambda item, output: float(item["reference_answer"] in output),
        remote_url=notes_server_url,
        remote_transport="streamable_http",
        remote_headers={"X-Token": "abc"},
    )
    item = {
        "user_query": "When is the meeting today?",
        "tool_arguments": {"name": "today"},
        "reference_answer": "3pm",
        "additional_context": {},
    }

    # Each call opens a new session
    for _ in range(2):
        result = adapter.evaluate([item, item], {"tool_description": "Read a note."})

        assert [output["tool_response"] for output in result.outputs] == ["today: meeting at 3pm, token abc"] * 2
        assert result.scores == [1.0, 1.0]
