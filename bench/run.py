#!/usr/bin/env python3
"""Run base vs +pycalc-pro arms against an OpenAI-compatible local server.

Usage:
  python bench/run.py --arm tool --limit 100 --url http://127.0.0.1:18080
  python bench/run.py --arm base --limit 100 --url http://127.0.0.1:18080
  python bench/run.py --summarize bench/results/tool.jsonl bench/results/base.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import pycalc_protocol as proto  # noqa: E402

SYS_TOOL = proto.SYSTEM_PROMPT + " After the tool returns a value, reply with ONLY the final number."
SYS_BASE = "Solve the problem. Reply with ONLY the final numeric value, no words, no units, no explanation."

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")
_FRAC_RE = re.compile(r"-?\d+/\d+")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def clean_text(text: str) -> str:
    t = (text or "").translate(_SUP)
    t = re.sub(r"\^\s*\{?\s*[-+]?\d+\s*\}?", " ", t)  # drop unit exponents like m^3
    t = re.sub(r"(\d)\s*[×x*]\s*10\s*\^?\s*(-?\d+)", r"\1e\2", t)  # 6.6 × 10^-19 -> 6.6e-19
    return t


def gold_float(ans) -> float:
    from fractions import Fraction

    a = str(ans)
    if "/" in a and " " not in a and not a.startswith("0."):
        n, d = a.split("/", 1)
        if n.lstrip("-").isdigit() and d.isdigit():
            return float(Fraction(int(n), int(d)))
    return float(a)


def parse_number(text: str):
    if not text:
        return None
    t = clean_text(text).replace(",", "")
    # equations like "3 * 4 = 12": only look after the last '='
    if "=" in t:
        t = t.rsplit("=", 1)[-1]
    mf = _FRAC_RE.findall(t)
    mn = _NUM_RE.findall(t)
    if mf and (not mn or t.rfind(mf[-1]) >= t.rfind(mn[-1])):
        try:
            a, b = mf[-1].split("/")
            return float(a) / float(b)
        except Exception:
            pass
    if not mn:
        return None
    try:
        return float(mn[-1])
    except Exception:
        return None



def chat(url: str, messages, tools=None, max_tokens=160, retries=2):
    body = {"model": "local", "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except Exception as e:  # network hiccup -> retry
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat failed: {last}")


def run_base(item, url):
    out = chat(url, [{"role": "system", "content": SYS_BASE}, {"role": "user", "content": item["prompt"]}], tools=None, max_tokens=96)
    msg = out["choices"][0]["message"]
    content = msg.get("content") or ""
    got = parse_number(content)
    gold = gold_float(item["answer"])
    ok = got is not None and math.isclose(got, gold, rel_tol=1e-5, abs_tol=1e-9)
    return {
        "id": item["id"], "category": item["category"], "ok": ok, "answer": item["answer"], "got": got,
        "raw": content[:200], "completion_tokens": out.get("usage", {}).get("completion_tokens", 0),
        "valid_call": None, "retries": 0, "tool_calls": 0,
    }


def run_tool(item, url):
    msgs = [{"role": "system", "content": SYS_TOOL}, {"role": "user", "content": item["prompt"]}]
    tokens = 0
    retries = 0
    tool_calls = 0
    valid_first = False
    valid_any = False
    got = None
    final = ""
    last_err = ""
    for step in range(5):
        out = chat(url, msgs, tools=proto.openai_tools(), max_tokens=192)
        tokens += out.get("usage", {}).get("completion_tokens", 0)
        msg = out["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            final = msg.get("content") or ""
            got = parse_number(final)
            break
        tool_calls += 1
        tc = tcs[0]
        raw = tc.get("function", {}).get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            args = None
        if isinstance(args, dict):
            res = proto.handle(args)
        else:
            res = {"ok": False, "error": {"code": "PARSE", "message": "arguments are not valid JSON",
                                           "hint": 'pass JSON like {"op":"eval","expression":"2+2"}'}}
        res_ok = bool(res.get("ok"))
        if res_ok:
            valid_any = True
            if tool_calls == 1:
                valid_first = True
        else:
            last_err = res.get("error", {}).get("code", "ERROR")
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        msgs.append({"role": "tool", "tool_call_id": tc.get("id", "0"), "content": json.dumps(res)})
        if res_ok:
            msgs.append({"role": "user", "content": "Reply with ONLY the final numeric value."})
        if not res_ok and tool_calls > 1:
            break  # already over the 1-retry budget
    gold = gold_float(item["answer"])
    ok = got is not None and math.isclose(got, gold, rel_tol=1e-5, abs_tol=1e-9)
    return {
        "id": item["id"], "category": item["category"], "ok": ok, "answer": item["answer"], "got": got,
        "raw": final[:200], "completion_tokens": tokens, "valid_call": valid_any,
        "valid_first": valid_first, "retries": max(0, tool_calls - 1), "tool_calls": tool_calls, "last_error": last_err,
    }


def summarize(paths):
    for p in paths:
        path = pathlib.Path(p)
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        n = len(rows)
        acc = sum(r["ok"] for r in rows) / n
        toks = sum(r.get("completion_tokens", 0) for r in rows) / n
        line = f"{path.name}: n={n} acc={acc:.1%} avg_out_tokens={toks:.1f}"
        if rows[0].get("valid_call") is not None:
            vc = sum(bool(r.get("valid_call")) for r in rows) / n
            vf = sum(bool(r.get("valid_first")) for r in rows) / n
            line += f" valid_call={vc:.1%} valid_first={vf:.1%} retried={sum(r.get('retries',0)>0 for r in rows)}"
        print(line)
        cats = sorted({r["category"] for r in rows})
        for c in cats:
            sub = [r for r in rows if r["category"] == c]
            extra = f" valid={sum(bool(r.get('valid_call')) for r in sub)}/{len(sub)}" if rows[0].get("valid_call") is not None else ""
            print(f"    {c:15s} acc={sum(r['ok'] for r in sub)}/{len(sub)}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["tool", "base"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", nargs="*")
    args = ap.parse_args()
    if args.summarize is not None:
        summarize(args.summarize or [])
        return 0
    tasks = json.loads((ROOT / "data" / "tasks.json").read_text())[args.offset: args.offset + args.limit]
    out_path = pathlib.Path(args.out or (ROOT / "results" / f"{args.arm}.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out_path.open("a") as f:
        for i, item in enumerate(tasks):
            fn = run_tool if args.arm == "tool" else run_base
            try:
                rec = fn(item, args.url)
            except Exception as e:
                rec = {"id": item["id"], "category": item["category"], "ok": False, "error": str(e), "answer": item["answer"]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(f"{args.arm}: {i+1}/{len(tasks)} elapsed={time.time()-t0:.0f}s last_ok={rec['ok']}", flush=True)
    summarize([out_path])
    return 0


if __name__ == "__main__":
    sys.exit(main())
