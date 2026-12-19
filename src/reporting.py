"""Small helpers that turn pandas objects into Markdown tables for the docs/ reports.

Kept dependency-free (no tabulate) so the reports regenerate with requirements.txt only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _fmt(v, digits: int) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}" if abs(int(v)) >= 10000 else str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        if float(v).is_integer() and abs(v) < 1e12:
            return str(int(v))
        return f"{v:.{digits}f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame | pd.Series, digits: int = 4, index: bool = True,
             index_name: str | None = None) -> str:
    """Render a DataFrame (or Series) as a GitHub Markdown table."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    cols = [str(c) for c in df.columns]
    header = ([index_name or (df.index.name or "")] if index else []) + cols
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for idx, row in df.iterrows():
        cells = ([_fmt(idx, digits)] if index else []) + [_fmt(v, digits) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_records(rows: list[dict], digits: int = 4) -> str:
    """Render a list of dicts (same keys) as a Markdown table."""
    return md_table(pd.DataFrame(rows), digits=digits, index=False)


def code_block(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text.rstrip()}\n```"
