"""Simpan dan pulihkan cache fitur lewat Kaggle Dataset.

Kaggle memulai container baru setiap run, jadi cache di `/kaggle/working` hilang dan fitur
deep harus diekstrak ulang. Skrip ini menutup biaya itu:

* `restore` — kalau dataset cache dilampirkan ke notebook, salin isinya ke cache varian aktif
  (`TB_WORK/cache`, `cache_seg`, `cache_quick`, atau `cache_quick_seg`).
  Pipeline tetap memeriksa fingerprint, jadi cache milik data lain tidak akan dipakai.
* `publish` — unggah cache sebagai dataset privat milik akun notebook. Dilewati kalau run
  ini hanya memulihkan cache (tidak ada yang baru).

Pemakaian di notebook, berurutan:

    python src/kaggle_cache.py restore
    python src/get_data.py
    python src/tb_pipeline.py
    python src/kaggle_cache.py publish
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
VARIANT_SUFFIX = ("_quick" if QUICK else "") + ("_seg" if LUNG_SEGMENT else "")
CACHE = WORK / f"cache{VARIANT_SUFFIX}"
SLUG_BASE = os.environ.get("TB_CACHE_SLUG", "tebecege-cache")
SLUG = SLUG_BASE + ("-quick" if QUICK else "") + ("-seg" if LUNG_SEGMENT else "")
TITLE = "TBCege feature cache"
RESTORED_MARK = ".dipulihkan"


def restore() -> None:
    if not INPUT.exists():
        print("tidak ada", INPUT, "- lewati pemulihan cache")
        return

    kandidat = sorted(p for p in INPUT.rglob(SLUG) if p.is_dir() and p.name == SLUG)
    if not kandidat:
        print(f"dataset cache '{SLUG}' tidak dilampirkan - cache akan dihitung")
        return

    src = kandidat[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.rglob("*"):
        if not f.is_file() or f.name == "dataset-metadata.json":
            continue
        dst = CACHE / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(f, dst)
            n += 1

    (CACHE / RESTORED_MARK).write_text(src.name, encoding="utf-8")
    print(f"cache dipulihkan: {n} berkas dari {src}")


def publish() -> None:
    if (CACHE / RESTORED_MARK).exists():
        print("cache hanya dipulihkan, tidak ada yang baru - lewati publikasi")
        return
    if not CACHE.exists() or not any(CACHE.iterdir()):
        print("cache kosong - lewati publikasi")
        return

    user = os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        print("KAGGLE_USERNAME tidak tersedia - lewati publikasi")
        return

    stage = WORK / "cache_publish"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    total = 0
    for f in CACHE.rglob("*"):
        if f.is_file() and f.suffix in {".npy", ".npz", ".json", ".txt"}:
            dst = stage / f.relative_to(CACHE)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            total += f.stat().st_size

    meta = {"title": TITLE, "id": f"{user}/{SLUG}", "licenses": [{"name": "CC0-1.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"mengunggah cache ({total / 1e6:.0f} MB) ke {meta['id']}")

    for cmd in (["kaggle", "datasets", "version", "-p", str(stage), "-m", "perbarui cache fitur"],
                ["kaggle", "datasets", "create", "-p", str(stage)]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(r.stdout[-1200:])
            print(f"selesai. Lampirkan '{meta['id']}' ke notebook agar run berikutnya instan.")
            return
        print(f"  {cmd[1]} {cmd[2]} gagal: {(r.stderr or r.stdout)[-400:]}")

    raise RuntimeError("gagal mempublikasikan cache")


if __name__ == "__main__":
    aksi = sys.argv[1] if len(sys.argv) > 1 else ""
    if aksi == "restore":
        restore()
    elif aksi == "publish":
        publish()
    else:
        sys.exit(__doc__)
