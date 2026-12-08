"""Bangun notebook .ipynb dari `src/tb_pipeline.py`.

Pipeline adalah satu-satunya sumber kebenaran. Berkas ini memecahnya menjadi sel notebook:
setiap banner `# --- Judul ---` menjadi sel markdown, kode di antaranya menjadi sel kode.

Pemakaian:
    python notebooks/build_notebook.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src" / "tb_pipeline.py"
DST = HERE / "tb_merged_kaggle.ipynb"

BANNER = re.compile(r"^# --- (.+?) -+$")
HEADER = '''"""Pipeline skrining TB paru: normal vs tuberkulosis pada rontgen dada.

Menggabungkan dua dataset Kaggle (QUB 3.500/700 + PK 514/2.494), dedup SHA-256 + pHash dengan
konfirmasi piksel, CLAHE + resize 224, split stratified 70/15/15, fitur deep dari tiga backbone
ImageNet + LBP/Gabor, lalu LR/SVM/RF dengan metrik, CI bootstrap, CAM, dan uji luar NLM.

Jalankan:  python src/tb_pipeline.py
Variabel lingkungan:
    TB_INPUT   akar dataset        (bawaan /kaggle/input)
    TB_WORK    akar kerja + cache  (bawaan /kaggle/working)
    TB_QUICK   1 = subset cepat untuk uji alur
"""
'''


def split_sections(text: str):
    """(judul, kode) — judul None untuk bagian pembuka."""
    sections, title, buf = [], None, []
    for line in text.splitlines():
        m = BANNER.match(line)
        if m:
            sections.append((title, buf))
            title, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    sections.append((title, buf))
    return sections


def as_lines(block):
    lines = [l for l in block]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    if text.startswith(HEADER):
        text = text[len(HEADER):]

    cells = []
    for title, block in split_sections(text):
        code = as_lines(block)
        if not code:
            continue
        if title:
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": [f"## {title}\n"]})
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": code})

    intro = [
        "# Skrining TB paru dari rontgen dada — gabungan dua dataset Kaggle\n",
        "\n",
        "Notebook ini dihasilkan dari [`src/tb_pipeline.py`](https://github.com/kmilaz/tebecege/blob/main/src/tb_pipeline.py);",
        " kode yang sama ada di repo dan bisa dijalankan langsung sebagai skrip.\n",
        "\n",
        "| Sumber | Normal | TB |\n",
        "|---|---|---|\n",
        "| QUB `tawsifurrahman/tuberculosis-tb-chest-xray-dataset` | 3.500 | 700 |\n",
        "| PK `yasserhessein/tuberculosis-chest-x-rays-images` | 514 | 2.494 |\n",
        "\n",
        "**Dataset yang perlu dilampirkan (Add Data):** keempat slug di atas plus",
        " `raddar/tuberculosis-chest-xrays-shenzhen` dan `raddar/tuberculosis-chest-xrays-montgomery`.\n",
        "Kalau tidak dilampirkan, `get_data.py` mengunduhnya lewat Kaggle API.\n",
        "\n",
        "**Pengaturan:** GPU T4, Internet **On**. Hasil ditulis ke `/kaggle/working/out[_quick][_seg]/`.\n",
    ]
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": intro})

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    print(f"{DST.name}: {len(cells)} sel ({n_code} kode)")


if __name__ == "__main__":
    main()
