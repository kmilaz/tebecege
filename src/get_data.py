"""Pastikan keempat dataset tersedia, lalu cetak akar dataset yang dipakai.

Dipakai di Kaggle Notebook sebelum menjalankan pipeline. Dua jalur:

1. **Lampiran notebook** — kalau keempat dataset sudah ada di `TB_INPUT` (bawaan
   `/kaggle/input`), tidak ada yang diunduh.
2. **Unduh lewat Kaggle API** — kalau tidak lengkap, tiap dataset diunduh ke
   `TB_WORK/data/<slug>` memakai kredensial notebook itu sendiri.

Keluaran: baris terakhir stdout adalah akar dataset, sehingga runner bisa memakainya:

    root=$(python src/get_data.py | tail -1)
"""

import os
import subprocess
import sys
from pathlib import Path

DATASETS = {
    "tawsifurrahman/tuberculosis-tb-chest-xray-dataset": ("TB_Chest_Radiography_Database", "Tuberculosis"),
    "yasserhessein/tuberculosis-chest-x-rays-images": ("Dataset of Tuberculosis Chest X-rays Images", "TB Chest X-rays"),
    "raddar/tuberculosis-chest-xrays-shenzhen": ("images", "*.png"),
    "raddar/tuberculosis-chest-xrays-montgomery": ("images", "*.png"),
}

INPUT = Path(os.environ.get("TB_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TB_WORK", "/kaggle/working"))


def present(root: Path) -> dict:
    """Dataset mana yang sudah bisa dibaca di bawah `root`."""
    found = {}
    for slug, (marker, sub) in DATASETS.items():
        found[slug] = False
        if not root.exists():
            continue
        for cand in root.rglob(marker):
            if cand.is_dir() and any(cand.rglob(sub)):
                found[slug] = True
                break
    return found


def main() -> None:
    found = present(INPUT)
    missing = [s for s, ok in found.items() if not ok]

    if not missing:
        print(f"semua dataset ada di {INPUT}")
        print(INPUT)
        return

    dest = WORK / "data"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"dataset belum lengkap di {INPUT}; mengunduh {len(missing)} dataset ke {dest}")

    for slug in missing:
        target = dest / slug.split("/")[1]
        target.mkdir(parents=True, exist_ok=True)
        print(f"  unduh {slug} -> {target}", flush=True)
        proc = subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(target), "--unzip"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-2000:])
            raise RuntimeError(f"gagal mengunduh {slug}")

    print(dest)


if __name__ == "__main__":
    main()
