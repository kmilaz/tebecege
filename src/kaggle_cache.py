"""Simpan dan pulihkan cache lewat Kaggle Dataset.

Kaggle memulai container baru setiap run, jadi semua yang ditulis ke `/kaggle/working` hilang.
Skrip ini menutup biaya itu untuk dua artefak yang mahal dibuat:

* `cache` — fitur deep + handcrafted (`TB_WORK/cache*`).
* `masks` — mask paru dari PSPNet (`TB_MASKS`, bawaan `TB_WORK/masks`).

Pemakaian di notebook, berurutan:

    python src/kaggle_cache.py restore          # fitur, bila datasetnya dilampirkan
    python src/kaggle_cache.py restore masks    # mask paru, bila datasetnya dilampirkan
    python src/get_data.py
    python src/segment_lung.py masks            # dilewati otomatis kalau mask sudah pulih
    python src/tb_pipeline.py
    python src/kaggle_cache.py publish          # unggah fitur
    python src/kaggle_cache.py publish masks    # unggah mask

Varian (`TB_QUICK`, `TB_LUNG_SEGMENT`) memakai direktori dan slug dataset sendiri, jadi
publikasi satu varian tidak menimpa varian lain.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path(os.environ.get("TB_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TB_WORK", "/kaggle/working"))
QUICK = os.environ.get("TB_QUICK", "0") == "1"
LUNG_SEGMENT = os.environ.get("TB_LUNG_SEGMENT", "0") == "1"

SUFFIX = ("_quick" if QUICK else "") + ("_seg" if LUNG_SEGMENT else "")
SLUG_SUFFIX = ("-quick" if QUICK else "") + ("-seg" if LUNG_SEGMENT else "")
SLUG_BASE = os.environ.get("TB_CACHE_SLUG", "tebecege-cache")
MASK_SLUG_BASE = os.environ.get("TB_MASK_SLUG", "tebecege-masks")

TARGETS = {
    "cache": {
        "dir": WORK / f"cache{SUFFIX}",
        "slug": SLUG_BASE + SLUG_SUFFIX,
        "title": "TBCege feature cache",
        "exts": {".npy", ".npz", ".json", ".txt"},
        "label": "cache fitur",
    },
    "masks": {
        "dir": Path(os.environ.get("TB_MASKS", f"{WORK}/masks")),
        "slug": MASK_SLUG_BASE + ("-quick" if QUICK else ""),
        "title": "TBCege lung masks",
        "exts": {".png", ".json", ".txt"},
        "label": "mask paru",
    },
}

RESTORED_MARK = ".dipulihkan"


def restore(nama: str) -> None:
    t = TARGETS[nama]
    tujuan, slug = t["dir"], t["slug"]

    if not INPUT.exists():
        print(f"tidak ada {INPUT} - lewati pemulihan {t['label']}")
        return

    kandidat = sorted(p for p in INPUT.rglob(slug) if p.is_dir() and p.name == slug)
    if not kandidat:
        print(f"dataset '{slug}' tidak dilampirkan - {t['label']} akan dibuat")
        return

    src = kandidat[0]
    tujuan.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.rglob("*"):
        if not f.is_file() or f.name == "dataset-metadata.json":
            continue
        dst = tujuan / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(f, dst)
            n += 1

    (tujuan / RESTORED_MARK).write_text(src.name, encoding="utf-8")
    print(f"{t['label']} dipulihkan: {n} berkas dari {src}")


def publish(nama: str) -> None:
    t = TARGETS[nama]
    sumber, slug = t["dir"], t["slug"]

    if (sumber / RESTORED_MARK).exists():
        print(f"{t['label']} hanya dipulihkan, tidak ada yang baru - lewati publikasi")
        return
    if not sumber.exists() or not any(sumber.rglob("*")):
        print(f"{t['label']} kosong - lewati publikasi")
        return

    user = os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        print("KAGGLE_USERNAME tidak tersedia - lewati publikasi")
        return

    stage = WORK / f"publish_{nama}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    total = 0
    for f in sumber.rglob("*"):
        if f.is_file() and f.suffix in t["exts"]:
            dst = stage / f.relative_to(sumber)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            total += f.stat().st_size

    meta = {"title": t["title"], "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"mengunggah {t['label']} ({total / 1e6:.0f} MB) ke {meta['id']}")

    for cmd in (["kaggle", "datasets", "version", "-p", str(stage), "-m", f"perbarui {t['label']}"],
                ["kaggle", "datasets", "create", "-p", str(stage)]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(r.stdout[-1000:])
            print(f"selesai. Lampirkan '{meta['id']}' agar run berikutnya tidak menghitung ulang.")
            return
        print(f"  {cmd[2]} gagal: {(r.stderr or r.stdout)[-300:]}")

    raise RuntimeError(f"gagal mempublikasikan {t['label']}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    aksi = args[0] if args else ""
    target = args[1] if len(args) > 1 else "cache"
    if target not in TARGETS:
        sys.exit(f"target tidak dikenal: {target} (pilih: {', '.join(TARGETS)})")
    if aksi == "restore":
        restore(target)
    elif aksi == "publish":
        publish(target)
    else:
        sys.exit(__doc__)
