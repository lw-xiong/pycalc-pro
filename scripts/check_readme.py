#!/usr/bin/env python3
"""Check that every benchmark number and referenced file in README.md matches the repo.

Run: python3 scripts/check_readme.py   (exit 0 = consistent)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READMEP = ROOT / "README.md"

# README model label -> (base jsonl, tool jsonl, expected valid-call %)
MODELS = {
    "Huihui-Qwen3.5-2B Q5_K_M": ("base.jsonl", "tool.jsonl", 92),
    "Qwen2.5-1.5B-Instruct Q4_K_M": ("qwen15-base.jsonl", "qwen15-tool.jsonl", 89),
    "Spark-X2.5-4B Q4_K_S": ("spark-base.jsonl", "spark-tool.jsonl", 87),
    "Qwen2.5-0.5B-Instruct Q4_K_M": ("qwen05-base.jsonl", "qwen05-tool.jsonl", 62),
}


def acc(path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    n = len(rows)
    a = sum(1 for r in rows if r.get("ok")) / n
    v = sum(1 for r in rows if r.get("valid_call")) / n if rows and rows[0].get("valid_call") is not None else None
    return n, a, v


def main() -> int:
    readme = READMEP.read_text()
    errs = []

    # version must match the package version
    version = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "pycalc.py").read_text()).group(1)
    if f"v{version}" not in readme and version not in readme:
        errs.append(f"README does not mention version {version}")

    # benchmark table rows
    for label, (bf, tf, exp_valid) in MODELS.items():
        nb, ab, _ = acc(ROOT / "bench" / "results" / bf)
        nt, at, vt = acc(ROOT / "bench" / "results" / tf)
        if not (nb == nt == 100):
            errs.append(f"{label}: expected 100 tasks per arm, got {nb}/{nt}")
        bp, tp, vp = round(ab * 100), round(at * 100), round(vt * 100)
        if vp != exp_valid:
            errs.append(f"{label}: valid-call {vp}% != expected {exp_valid}% (README stale?)")
        row = re.search(re.escape(label) + r"[^\n]*", readme)
        if not row:
            errs.append(f"{label}: row missing from README")
            continue
        line = row.group(0)
        for needle in (f"{bp}%", f"{tp}%", f"{vp}%"):
            if needle not in line:
                errs.append(f"{label}: expected {needle} in README row: {line}")

    # linked local files must exist
    for m in re.finditer(r"\]\(([^)#][^)]*)\)", readme):
        target = m.group(1).split("?")[0]
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (ROOT / target).exists():
            errs.append(f"broken local link: {target}")
    for m in re.finditer(r'(?:src|srcset)="([^"]+)"', readme):
        target = m.group(1)
        if target.startswith(("http://", "https://")):
            continue
        if not (ROOT / target).exists():
            errs.append(f"broken image: {target}")

    if errs:
        print("README check FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"README check passed: {len(MODELS)} benchmark rows match bench/results JSONL, version {version}, all local links exist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
