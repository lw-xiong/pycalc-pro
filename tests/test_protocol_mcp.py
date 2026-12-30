"""Phase 3 gate tests: tool protocol, MCP server, repair loop primitives."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

import pycalc_protocol as proto
from pycalc_ops import Calc

c = Calc()


# --- tool schema -------------------------------------------------------------------


def test_schemas_are_valid_and_identical_source():
    oa = proto.openai_tools()
    an = proto.anthropic_tools()
    mc = proto.mcp_tools()
    assert len(oa) == len(an) == len(mc) == 1
    assert oa[0]["function"]["name"] == proto.TOOL_NAME == "calc"
    assert an[0]["input_schema"] == oa[0]["function"]["parameters"] == mc[0]["inputSchema"]
    params = oa[0]["function"]["parameters"]
    assert params["required"] == ["op"]
    assert set(params["properties"]["op"]["enum"]) == {"eval", "convert", "physics", "verify", "batch", "help"}
    assert json.loads(json.dumps(oa))  # JSON-serialisable


# --- handle() ----------------------------------------------------------------------


def test_handle_eval_compact():
    r = proto.handle({"op": "eval", "expression": "2 + 2"}, c)
    assert r == {"ok": True, "value": "4"}
    r = proto.handle({"op": "eval", "expression": "1/3"}, c)
    assert r["ok"] and r["value"] == "1/3" and "exact" not in r  # exact values omit exact flag noise
    r = proto.handle({"op": "eval", "expression": "sqrt(2)"}, c)
    assert r["ok"] is True and r["exact"] is False and "approx" in r
    r = proto.handle({"op": "eval", "expression": "1/0"}, c)
    assert r["ok"] is False and r["error"]["code"] == "DIV_ZERO" and r["error"]["hint"]


def test_handle_convert_physics_verify():
    assert proto.handle({"op": "convert", "value": 100, "from_unit": "C", "to_unit": "F"}, c)["value"] == "212"
    r = proto.handle({"op": "physics", "name": "kinetic_energy", "args": [10, 5]}, c)
    assert r["ok"] and r["value"] == "125"
    r = proto.handle({"op": "verify", "claim": "125", "expression": "0.5 * 10 * 5**2"}, c)
    assert r["match"] is True and r["exact_match"] is True
    r = proto.handle({"op": "verify", "claim": "124", "expression": "0.5 * 10 * 5**2"}, c)
    assert r["match"] is False


def test_handle_batch_and_help():
    r = proto.handle({"op": "batch", "expressions": ["1+1", "1/0", "2*3"]}, c)
    assert r["ok"] and r["results"][0]["value"] == "2" and r["results"][1]["ok"] is False and r["results"][2]["value"] == "6"
    h = proto.handle({"op": "help"}, c)
    assert h["ok"] and "eval" in h["ops"] and "kinetic_energy" in h["functions"]


def test_handle_missing_fields_are_typed_errors_with_hints():
    for args in [{}, {"op": "eval"}, {"op": "convert", "value": 1}, {"op": "physics", "name": "force"},
                 {"op": "verify", "claim": "2"}, {"op": "nope"}, "not a dict"]:
        r = proto.handle(args, c)
        assert r["ok"] is False and r["error"]["code"] in ("PARSE", "INTERNAL")
        assert r["error"].get("hint"), (args, r)


def test_handle_never_raises_and_compact_output_is_small():
    r = proto.handle({"op": "eval", "expression": "2+2"}, c)
    assert len(json.dumps(r)) < 80
    r = proto.handle({"op": "eval", "expression": "(((("}, c)
    assert r["ok"] is False and len(json.dumps(r)) < 250


# --- text protocol -----------------------------------------------------------------


def test_text_protocol_parse_and_replace():
    text = "We need <<calc: 20% of 50>> then add 5."
    assert proto.parse_text_calls(text) == ["20% of 50"]
    out = proto.replace_text_calls(text, c)
    assert "<<calc result: 10>>" in out
    out2 = proto.replace_text_calls("try <<calc: 1/0>>", c)
    assert "<<calc error: DIV_ZERO" in out2 and "denominator" in out2
    assert proto.parse_text_calls("no calls here") == []


# --- MCP server --------------------------------------------------------------------


def _mcp_session(messages):
    payload = "".join(json.dumps(m) + "\n" for m in messages)
    p = subprocess.run([sys.executable, "pycalc_mcp.py"], input=payload, capture_output=True, text=True, cwd=".")
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return p.returncode, [json.loads(ln) for ln in lines]


def test_mcp_initialize_list_call():
    rc, resps = _mcp_session([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "calc", "arguments": {"op": "eval", "expression": "2^10"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "ping"},
    ])
    assert rc == 0
    by_id = {r["id"]: r for r in resps if "id" in r}
    assert set(by_id) == {1, 2, 3, 4, 5}
    assert by_id[1]["result"]["serverInfo"]["name"] == "pycalc-pro"
    assert by_id[1]["result"]["capabilities"]["tools"] is not None
    assert by_id[2]["result"]["tools"][0]["name"] == "calc"
    call = by_id[3]["result"]
    assert call["isError"] is False
    assert json.loads(call["content"][0]["text"])["value"] == "1024"
    assert by_id[4]["error"]["code"] == -32602
    assert by_id[5]["result"] == {}


def test_mcp_error_call_and_garbage_line():
    p = subprocess.run(
        [sys.executable, "pycalc_mcp.py"],
        input='not json\n{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"calc","arguments":{"op":"eval","expression":"1/0"}}}\n',
        capture_output=True, text=True, cwd=".",
    )
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["result"]["isError"] is True
    err = json.loads(lines[1]["result"]["content"][0]["text"])
    assert err["error"]["code"] == "DIV_ZERO" and err["error"]["hint"]
