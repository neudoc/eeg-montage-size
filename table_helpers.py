"""Formatting helpers for the manuscript tables: rounding half up, intervals, Markdown tables."""
from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

MINUS = chr(0x2212)
SOURCE_LABEL = {"Heukseok, Natus NeuroWorks": "Hospital A, Natus NeuroWorks", "Heukseok, Grass-Telefactor TWin": "Hospital A, Grass-Telefactor TWin",
                "Gwangmyeong, Natus NeuroWorks": "Hospital B, Natus NeuroWorks", "CAUEEG (public; evaluation only)": "CAUEEG (evaluation only)",
                "Heukseok Natus": "Hospital A, Natus", "Heukseok TWin": "Hospital A, TWin", "Gwangmyeong Natus": "Hospital B, Natus"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table(header: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def half_up(value: object, places: int) -> str:
    """Round half up from the decimal text of the value (the result files hold four decimals); minus sign as a true minus."""
    text = str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    if set(text) <= set("-0."):
        text = text.lstrip("-")
    return text.replace("-", MINUS)


def f2(value: object) -> str:
    return half_up(value, 2)


def f3(value: object) -> str:
    return half_up(value, 3)


def ci(row: dict[str, str], value: str, low: str, high: str, fmt=f3) -> str:
    joiner = " to " if MINUS in fmt(row[low]) + fmt(row[high]) else "–"
    return f"{fmt(row[value])} ({fmt(row[low])}{joiner}{fmt(row[high])})"


def p1(value: object) -> str:
    return half_up(Decimal(str(value)) * 100, 1)


def pct(row: dict[str, str], value: str, low: str, high: str) -> str:
    return f"{p1(row[value])} ({p1(row[low])}–{p1(row[high])})"


def spaced(montage: str) -> str:
    return montage.replace("-", ", ")


def n(value: object) -> str:
    return f"{int(float(value)):,}".replace(",", " ")
