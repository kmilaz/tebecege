"""Konversi berkas sumber format persen (`# %%`) menjadi notebook .ipynb.

Pemakaian:
    python notebooks/to_ipynb.py notebooks/kaggle_run.py [keluaran.ipynb]
"""

import json
import re
import sys
from pathlib import Path

MARKER = re.compile(r"^# %%(.*)$")


def split_cells(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        m = MARKER.match(line)
        if m:
            if cur:
                cells.append((kind, cur))
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            cur = []
        else:
            cur.append(line)
    if cur:
        cells.append((kind, cur))
    return cells


def md_source(lines):
    out = []
    for line in lines:
        if line.startswith("# "):
            out.append(line[2:])
        elif line.strip() == "#":
            out.append("")
        else:
            out.append(line)
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return [l + "\n" for l in out[:-1]] + ([out[-1]] if out else [])


def code_source(lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else [])


def convert(src: Path, dst: Path) -> None:
    cells = []
    for kind, lines in split_cells(src.read_text(encoding="utf-8")):
        if kind is None:
            continue
        body = md_source(list(lines)) if kind == "markdown" else code_source(list(lines))
        if not body:
            continue
        cell = {"cell_type": kind, "metadata": {}, "source": body}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {
                "accelerator": "gpu",
                "dataSources": [
                    "tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
                    "yasserhessein/tuberculosis-chest-x-rays-images",
                    "raddar/tuberculosis-chest-xrays-shenzhen",
                    "raddar/tuberculosis-chest-xrays-montgomery",
                ],
                "isInternetEnabled": True,
                "isGpuEnabled": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with dst.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(nb, indent=1, ensure_ascii=False))
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    print(f"{dst}: {len(cells)} sel ({n_code} kode)")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".ipynb")
    convert(src, dst)


if __name__ == "__main__":
    main()
