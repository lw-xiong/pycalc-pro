#!/usr/bin/env python3
"""Build the deterministic benchmark task set (100 items, 5 categories)."""
from __future__ import annotations

import json
import math
import pathlib
import random
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "data" / "tasks.json"


def fmt(x) -> str:
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    # terminating decimal?
    d = f.denominator
    a = b = 0
    while d % 2 == 0:
        d //= 2
        a += 1
    while d % 5 == 0:
        d //= 5
        b += 1
    if d == 1:
        from decimal import Decimal, localcontext

        n = max(a, b)
        with localcontext() as ctx:
            ctx.prec = len(str(abs(f.numerator))) + n + 3
            s = Decimal(f.numerator) / Decimal(f.denominator)
        out = format(s, "f")
        return out.rstrip("0").rstrip(".") if "." in out else out
    return f"{f.numerator}/{f.denominator}"


def build(seed: int = 20261230):
    rng = random.Random(seed)
    tasks = []

    def add(cat, prompt, answer, expression=None):
        tasks.append({"id": len(tasks) + 1, "category": cat, "prompt": prompt, "answer": str(answer), "expression": expression})

    # 25 multi-digit arithmetic
    for _ in range(25):
        a = rng.randint(1000, 999999)
        b = rng.randint(100, 9999)
        op = rng.choice(["+", "-", "*"])
        gold = {"+": a + b, "-": a - b, "*": a * b}[op]
        add("arithmetic", f"What is {a} {op} {b}?", fmt(gold), f"{a} {op} {b}")

    # 20 decimals & percentages
    for _ in range(6):
        a = round(rng.randint(11, 199) / 100, 2)
        b = round(rng.randint(11, 199) / 100, 2)
        gold = Fraction(str(a)) + Fraction(str(b))
        add("decimal_percent", f"Compute {a} + {b}.", fmt(gold), f"{a} + {b}")
    for _ in range(6):
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 60, 75])
        n = rng.randint(20, 900)
        gold = Fraction(p, 100) * n
        add("decimal_percent", f"What is {p}% of {n}?", fmt(gold), f"{p}% of {n}")
    for _ in range(5):
        a = rng.choice([1.25, 2.5, 0.75, 3.6, 4.8, 1.2])
        b = rng.choice([8.4, 6.5, 12.5, 0.4, 2.2])
        gold = Fraction(str(a)) * Fraction(str(b))
        add("decimal_percent", f"Multiply {a} by {b}.", fmt(gold), f"{a} * {b}")
    for _ in range(3):
        e = rng.choice([10, 12, 15, 20, 24])
        gold = 2 ** e
        add("decimal_percent", f"What is 2 raised to the power of {e}?", fmt(gold), f"2^{e}")

    # 15 unit conversions
    unit_pairs = [
        ("100 km/h", "m/s", Fraction(250, 9)), ("5 km", "m", Fraction(5000)), ("100 kg", "lb", Fraction(100 * 10**8, 45359237)),
        ("100 C", "F", Fraction(212)), ("32 F", "C", Fraction(0)), ("1 h", "s", Fraction(3600)), ("1 L", "m^3", Fraction(1, 1000)),
        ("1 kWh", "J", Fraction(3600000)), ("1 atm", "Pa", Fraction(101325)), ("1 GB", "MB", Fraction(1000)),
        ("1 GiB", "MiB", Fraction(1024)), ("1 mi", "km", Fraction(1609344, 1000000)), ("60 mi/h", "km/h", Fraction(9656064, 100000)),
        ("1 bar", "kPa", Fraction(100)), ("1 minute", "s", Fraction(60)),
    ]
    for src, dst, gold in unit_pairs:
        add("units", f"Convert {src} to {dst}.", fmt(gold), f"convert({src.split()[0]}, {src.split()[1]}, {dst})")

    # 14 physics
    phys = [
        ("kinetic energy of a 10 kg object moving at 5 m/s (in joules)", 125),
        ("potential energy of a 10 kg object at 10 m height with g=9.80665 m/s^2 (in joules)", 10 * 9.80665 * 10),
        ("force needed to accelerate 2 kg at 3 m/s^2 (in newtons)", 6),
        ("work done by 10 N over 5 m (in joules)", 50),
        ("power of 100 J done in 5 s (in watts)", 20),
        ("momentum of 2 kg at 3 m/s (kg m/s)", 6),
        ("density of 2 kg in 4 m^3 (kg/m^3)", 0.5),
        ("pressure of 100 N on 2 m^2 (in pascals)", 50),
        ("acceleration from 0 to 10 m/s in 2 s (m/s^2)", 5),
        ("wave speed with frequency 50 Hz and wavelength 2 m (m/s)", 100),
        ("voltage across 2 ohm with 3 A current (volts)", 6),
        ("photon energy for frequency 1e15 Hz (joules)", 6.62607015e-34 * 1e15),
        ("de Broglie wavelength for momentum 1e-24 kg m/s (meters)", 6.62607015e-34 / 1e-24),
        ("Coulomb force between 1 C and 1 C at 1 m (newtons)", 8.9875517923e9),
    ]
    for prompt, gold in phys:
        add("physics", f"What is the {prompt}?", fmt(Fraction(str(gold))) if isinstance(gold, float) else fmt(gold))

    # 26 word problems
    word = [
        ("A book costs $12. A store sells 17 copies. How much money do they make?", 12 * 17),
        ("You drive at 65 mph for 3.5 hours. How far do you travel in miles?", 227.5),
        ("A shirt costs $48. It is discounted by 25%. What is the sale price in dollars?", 36),
        ("A rectangle is 12 cm by 7 cm. What is its area in square cm?", 84),
        ("What is the average of 4, 9, 15, and 20?", 12),
        ("A tank holds 240 liters. After using 3/8 of it, how many liters remain?", 150),
        ("A train travels 324 km in 4 hours. What is its average speed in km/h?", 81),
        ("A recipe needs 2.5 cups of flour per batch. How many cups for 6 batches?", 15),
        ("A $85 item is bought with 6% sales tax. What is the total in dollars?", 90.1),
        ("You buy 3 items at $7.50 each and 2 items at $4.25 each. What is the total in dollars?", 31),
        ("A worker earns $18 per hour and works 7.5 hours. How much do they earn in dollars?", 135),
        ("A pool is filled at 15 liters per minute for 40 minutes. How many liters are added?", 600),
        ("If 5 pens cost $12.50, what does 1 pen cost in dollars?", 2.5),
        ("A car uses 8 liters per 100 km. How many liters for 350 km?", 28),
        ("A number is increased by 30% to become 91. What was the original number?", 70),
        ("Three friends split a $58.50 bill equally. How much does each pay in dollars?", 19.5),
        ("A box has 6 rows of 8 apples, and 5 apples are removed. How many remain?", 43),
        ("What is 75% of 240?", 180),
        ("A 120-liter mixture is 25% juice. How many liters of juice are in it?", 30),
        ("A worker makes 120 parts in 8 hours. How many parts per hour?", 15),
        ("The perimeter of a square is 36 cm. What is its side length in cm?", 9),
        ("A $200 phone loses 15% of its value. What is it worth in dollars?", 170),
        ("A bus travels 180 km at 60 km/h. How many hours does the trip take?", 3),
        ("Two numbers add to 45. One is 17. What is the other?", 28),
        ("A shop sells 250 items at $12 each and pays $1800 in costs. What is the profit in dollars?", 1200),
        ("You save $45 per week. How many weeks to save $585?", 13),
    ]
    for prompt, gold in word:
        add("word", prompt, fmt(Fraction(str(gold)) if isinstance(gold, float) else gold))

    assert len(tasks) == 100, len(tasks)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(tasks, indent=1))
    return tasks


if __name__ == "__main__":
    ts = build()
    from collections import Counter

    print(len(ts), Counter(t["category"] for t in ts))
    print("answer samples:", [(t["prompt"][:30], t["answer"]) for t in ts[-3:]])
