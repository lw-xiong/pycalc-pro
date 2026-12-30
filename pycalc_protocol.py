"""One tool definition, three wire formats: OpenAI JSON schema, MCP, plain text."""
from __future__ import annotations

TOOL_NAME = "calc"
VERSION = "3.0.0.dev0"

DESCRIPTION = (
    "Exact math calculator. Use it for every arithmetic, percentage, unit, physics, or verification "
    "step instead of computing in your head. Returns exact values as strings."
)

PARAMETERS = {
    "type": "object",
    "properties": {
        "op": {
            "type": "string",
            "enum": ["eval", "convert", "physics", "verify", "batch", "help"],
            "description": "eval: math expression; convert: unit conversion; physics: SI formula; verify: check a claimed number; batch: many expressions; help: list supported functions.",
        },
        "expression": {"type": "string", "description": "Expression for eval, or the true expression for verify. Accepts ^, %, '20% of 50', unicode ops."},
        "value": {"type": ["string", "number"], "description": "Value to convert (op=convert)."},
        "from_unit": {"type": "string", "description": "Source unit, e.g. km/h (op=convert)."},
        "to_unit": {"type": "string", "description": "Target unit, e.g. m/s (op=convert)."},
        "name": {"type": "string", "description": "Physics formula name, e.g. kinetic_energy (op=physics)."},
        "args": {"type": "array", "items": {"type": ["number", "string"]}, "description": "SI arguments for the physics formula (op=physics)."},
        "claim": {"type": ["string", "number"], "description": "The number you want checked (op=verify)."},
        "expressions": {"type": "array", "items": {"type": "string"}, "description": "Expressions to evaluate (op=batch)."},
        "detail": {"type": "string", "enum": ["value", "steps"], "description": "Output detail level."},
    },
    "required": ["op"],
}

OPENAI_TOOL = {
    "type": "function",
    "function": {"name": TOOL_NAME, "description": DESCRIPTION, "parameters": PARAMETERS},
}

MCP_TOOL = {"name": TOOL_NAME, "description": DESCRIPTION, "inputSchema": PARAMETERS}

SYSTEM_PROMPT = (
    "You have one tool: calc. Never do arithmetic, percentages, unit conversions, or physics in your head. "
    "Call calc with {op:'eval', expression:'...'} for every numeric step, then use the returned value. "
    "If calc returns ok=false, read its hint and retry once with a corrected expression."
)

TEXT_PROTOCOL_DOC = (
    "If tool calling is unavailable, emit a line of the form <<calc: EXPRESSION>> and stop. "
    "The harness replaces it with <<calc result: VALUE>> or <<calc error: CODE - hint>>."
)


def openai_tools() -> list:
    return [OPENAI_TOOL]


def anthropic_tools() -> list:
    return [{"name": TOOL_NAME, "description": DESCRIPTION, "input_schema": PARAMETERS}]


def mcp_tools() -> list:
    return [MCP_TOOL]


def _compact_result(r: dict) -> dict:
    if r.get("ok"):
        out = {"ok": True, "value": r.get("value")}
        if r.get("exact") is False:
            out["exact"] = False
            if r.get("approx") is not None:
                out["approx"] = r["approx"]
        if r.get("unit"):
            out["unit"] = r["unit"]
        if r.get("steps"):
            out["steps"] = r["steps"]
        return out
    return {"ok": False, "error": r.get("error", {"code": "INTERNAL", "message": "unknown error"})}


def handle(args: dict, calc=None) -> dict:
    """Execute one calc tool call; returns a compact JSON-serialisable dict, never raises."""
    from pycalc_ops import Calc

    if not isinstance(args, dict):
        return {"ok": False, "error": {"code": "PARSE", "message": "arguments must be an object", "hint": "pass {'op':'eval','expression':'2+2'}"}}
    calc = calc or Calc()
    op = str(args.get("op", "")).lower()

    def fail(code, msg, hint=""):
        d = {"code": code, "message": msg}
        if hint:
            d["hint"] = hint
        return {"ok": False, "error": d}

    if op == "eval":
        expr = args.get("expression")
        if expr is None:
            return fail("PARSE", "missing 'expression'", "pass {'op':'eval','expression':'2+2'}")
        res = _compact_result(calc.eval(str(expr)).to_dict())
        if not res.get("ok"):
            err = res.get("error", {})
            if err.get("code") in ("UNKNOWN_NAME", "UNIT", "PARSE"):
                s = str(expr).lower()
                looks_convert = any(w in s for w in (" to ", " in ", "convert", " km", " m/s", " kg", " lb", " mph", "c to", "f to"))
                import re as _re2
                if looks_convert or (_re.search(r"\b(km|mi|kg|lb|m/s|km/h|°?c|°?f)\b", s) is not None):
                    err["hint"] = ("for unit conversions use op='convert' with value, from_unit, to_unit "
                                   "(e.g. {'op':'convert','value':100,'from_unit':'km/h','to_unit':'m/s'})")
        return res
    if op == "convert":
        val = args.get("value")
        fu = args.get("from_unit")
        tu = args.get("to_unit")
        if val is None or not fu or not tu:
            return fail("PARSE", "convert needs value, from_unit, to_unit", "e.g. {'op':'convert','value':5,'from_unit':'km/h','to_unit':'m/s'}")
        expr = f"convert({val}, {fu}, {tu})"
        return _compact_result(calc.eval(expr).to_dict())
    if op == "physics":
        name = args.get("name")
        vals = args.get("args", [])
        if not name or not isinstance(vals, list):
            return fail("PARSE", "physics needs name and args", "e.g. {'op':'physics','name':'kinetic_energy','args':[10,5]}")
        expr = f"{name}({', '.join(str(v) for v in vals)})"
        return _compact_result(calc.eval(expr).to_dict())
    if op == "verify":
        claim = args.get("claim")
        expr = args.get("expression")
        if claim is None or not expr:
            return fail("PARSE", "verify needs claim and expression", "e.g. {'op':'verify','claim':'0.3','expression':'0.1+0.2'}")
        res = calc.verify(str(claim), str(expr))
        return {"ok": True, **res.to_dict()}
    if op == "batch":
        exprs = args.get("expressions")
        if not isinstance(exprs, list):
            return fail("PARSE", "batch needs expressions: [...]", "pass {'op':'batch','expressions':['1+1','2*3']}")
        return {"ok": True, "results": [_compact_result(calc.eval(str(e)).to_dict()) for e in exprs[:64]]}
    if op == "help":
        from pycalc_ops import _CONSTS, _FUNCS, _PHYS_NAMES, _UNIT_FUNCS

        return {
            "ok": True,
            "ops": ["eval", "convert", "physics", "verify", "batch", "help"],
            "functions": list(_FUNCS) + list(_UNIT_FUNCS) + list(_PHYS_NAMES),
            "constants": list(_CONSTS),
            "units": "m km cm mm mi ft in kg g lb oz s min h day L m^3 J N W Pa bar atm C F K bit byte KB MB GB KiB MiB GiB deg rad",
            "examples": [
                {"op": "eval", "expression": "0.1 + 0.2"},
                {"op": "eval", "expression": "20% of 50"},
                {"op": "convert", "value": 5, "from_unit": "km/h", "to_unit": "m/s"},
                {"op": "physics", "name": "kinetic_energy", "args": [10, 5]},
                {"op": "verify", "claim": "125", "expression": "0.5 * 10 * 5**2"},
            ],
        }
    return fail("PARSE", f"unknown op {op!r}", "valid ops: eval, convert, physics, verify, batch, help")


import re as _re

_CALL_RE = _re.compile(r"<<\s*calc\s*:\s*(.*?)\s*>>", _re.S | _re.I)


def parse_text_calls(text: str) -> list[str]:
    return [m.group(1).strip() for m in _CALL_RE.finditer(text or "")]


def replace_text_calls(text: str, calc=None) -> str:
    """Replace each <<calc: expr>> with <<calc result: value>> or <<calc error: ...>>."""
    from pycalc_ops import Calc

    calc = calc or Calc()

    def repl(m):
        res = calc.eval(m.group(1).strip())
        if res.ok:
            return f"<<calc result: {res.value}>>"
        e = res.error
        hint = f" - {e.hint}" if e.hint else ""
        return f"<<calc error: {e.code} - {e.message}{hint}>>"

    return _CALL_RE.sub(repl, text or "")
