"""Minimal stdio MCP server exposing one tool: calc.

Protocol: newline-delimited JSON-RPC 2.0 over stdin/stdout (MCP stdio transport).
No dependency on the `mcp` package: ~100 lines of stdlib.
"""
from __future__ import annotations

import json
import sys

from pycalc_ops import Calc
from pycalc_protocol import MCP_TOOL, TOOL_NAME, VERSION, handle

SUPPORTED_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")


def _reply(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def dispatch(msg: dict, calc: Calc) -> dict | None:
    """Handle one JSON-RPC message; returns the response dict or None for notifications."""
    mid = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}
    is_notification = "id" not in msg

    def ok(result):
        return None if is_notification else {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, message):
        return None if is_notification else {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    if method == "initialize":
        proto = params.get("protocolVersion") if isinstance(params.get("protocolVersion"), str) else SUPPORTED_PROTOCOLS[0]
        if proto not in SUPPORTED_PROTOCOLS:
            proto = SUPPORTED_PROTOCOLS[-1]
        return ok({
            "protocolVersion": proto,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "pycalc-pro", "version": VERSION},
            "instructions": "Use calc for every arithmetic/percentage/unit/physics step. Never compute mentally.",
        })
    if method in ("notifications/initialized", "initialized"):
        return ok({}) if not is_notification else None
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [MCP_TOOL]})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name != TOOL_NAME:
            return err(-32602, f"unknown tool {name!r}; only '{TOOL_NAME}' is available")
        result = handle(args if isinstance(args, dict) else {}, calc)
        text = json.dumps(result, ensure_ascii=False)
        return ok({
            "content": [{"type": "text", "text": text}],
            "isError": not bool(result.get("ok", False)),
            "structuredContent": result,
        })
    if method == "resources/list":
        return ok({"resources": []})
    if method == "prompts/list":
        return ok({"prompts": []})
    return err(-32601, f"method not found: {method}")


def serve(instream=None, outstream=None):
    instream = instream or sys.stdin
    calc = Calc()
    for line in instream:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            _reply({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        if not isinstance(msg, dict):
            _reply({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}})
            continue
        try:
            resp = dispatch(msg, calc)
        except Exception as e:  # defensive: server must never die on one message
            resp = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": f"internal error: {type(e).__name__}: {e}"}}
        if resp is not None:
            _reply(resp)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("--help", "-h"):
        print('pycalc-pro MCP server (stdio).\n\nClaude/Cursor config:\n  "mcpServers": {"pycalc": {"command": "pycalc-mcp"}}')
        return 0
    return serve()


if __name__ == "__main__":
    sys.exit(main())
