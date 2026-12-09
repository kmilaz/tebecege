"""Simpan dan pulihkan cache fitur lewat Kaggle Dataset.

Kaggle memulai container baru setiap run, jadi cache di `/kaggle/working` hilang dan fitur
deep harus diekstrak ulang. Skrip ini menutup biaya itu:

* `restore` — kalau dataset cache dilampirkan ke notebook, salin isinya ke `TB_WORK/cache`.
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
CACHE = WORK / ("cache_quick" if QUICK else "cache")
SLUG = os.environ.get("TB_CACHE_SLUG", "tebecege-cache")
TITLE = "TBCege feature cache"
RESTORED_MARK = ".dipulihkan"



def nama_pengguna() -> str:
    """Username Kaggle dari env, kredensial CLI, atau `kaggle config view`."""
    for kunci in ("KAGGLE_USERNAME", "KAGGLE_USER"):
        if os.environ.get(kunci):
            return os.environ[kunci]
    kredensial = Path(os.path.expanduser("~/.kaggle/kaggle.json"))
    if kredensial.exists():
        try:
            return json.loads(kredensial.read_text(encoding="utf-8"))["username"]
        except (json.JSONDecodeError, KeyError):
            pass
    try:
        r = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True)
        for baris in (r.stdout or "").splitlines():
            if "username" in baris.lower() and ":" in baris:
                return baris.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    return ""


def restore() -> None:
    if not INPUT.exists():
        print("tidak ada", INPUT, "- lewati pemulihan cache")
        return

    kandidat = [p for p in INPUT.iterdir() if p.is_dir() and SLUG in p.name]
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

    user = nama_pengguna()
    if not user:
        print("nama pengguna Kaggle tidak diketahui - lewati publikasi")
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

    percobaan = (
        ["kaggle", "datasets", "create", "-p", str(stage)],
        ["kaggle", "datasets", "version", "-p", str(stage), "-m", "perbarui cache fitur"],
        ["kaggle", "datasets", "version", "-p", str(stage), "-m", "perbarui cache fitur", "--dir-mode", "zip"],
    )
    galat = []
    for cmd in percobaan:
        r = subprocess.run(cmd, capture_output=True, text=True)
        keluaran = ((r.stdout or "") + (r.stderr or "")).strip()
        if r.returncode == 0:
            print(keluaran[-800:])
            print(f"selesai. Lampirkan '{meta['id']}' ke notebook agar run berikutnya instan.")
            return
        galat.append(f"{' '.join(cmd[2:4])}: {keluaran[-400:]}")

    print("semua percobaan publikasi gagal:")
    for g in galat:
        print("  " + g)
    raise RuntimeError(
        "gagal mempublikasikan cache. Pastikan ~/.kaggle/kaggle.json ada atau KAGGLE_USERNAME/"
        "KAGGLE_KEY terisi, dan `kaggle datasets list` bisa dijalankan."
    )


if __name__ == "__main__":
    aksi = sys.argv[1] if len(sys.argv) > 1 else ""
    if aksi == "restore":
        restore()
    elif aksi == "publish":
        publish()
    else:
        sys.exit(__doc__)
