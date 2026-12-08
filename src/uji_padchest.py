"""Uji luar pada PadChest: grid contoh prediksi dari rumah sakit Spanyol.

PadChest (Hospital San Juan de Alicante / General Universitario de Alicante,
160.861 citra) dipakai sebagai sumber uji luar **ketiga** setelah TBX11K, karena
tidak ada satu pun citranya di data latih QUB/PK. Ini penting: QUB sudah memuat
Montgomery, Shenzhen, Belarus, NIAID, dan RSNA, sehingga semua sumber itu tidak
sah dipakai sebagai uji luar.

Label diambil dari laporan radiolog, bukan dari nama folder:
  positif : laporan memuat 'tuberculosis'
  negatif : laporan hanya 'normal', tanpa temuan lain

Hanya proyeksi frontal (PA/AP) yang dipakai. PadChest memuat 49.579 citra
lateral ('L') dan 14.346 'AP_horizontal', sedangkan model dilatih pada frontal.

Jumlah yang tersedia (frontal): 164 citra TB dari 140 pasien, 34.879 normal.

Pemakaian di notebook, setelah Detektor siap:

    from uji_padchest import jalankan
    hasil = jalankan(det, n=100, mode="seimbang")

Atau dari shell:

    python src/uji_padchest.py --n 100 --mode seimbang

Angka sensitivitas/spesifisitas yang dicetak hanya berlaku untuk citra yang
ditampilkan, bukan metrik resmi.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

from plot_uji_luar import gambar_grid, ringkas, tambah_cam

MODE_VALID = ("seimbang", "acak", "salah")
FRONTAL = ("pa", "ap")          # 'ap_horizontal' dan 'l' sengaja tidak dipakai
PINDAI_SALAH = 400


# --------------------------------------------------------------------------
# pencarian dataset
# --------------------------------------------------------------------------

def cari_padchest(inp: Path | None = None) -> tuple[Path, Path]:
    """Kembalikan (folder gambar 224, path csv label).

    Dataset Kaggle `wassimfouratelamri/padchest224-complete` berisi:
        images-224/images-224/<ImageID>.png
        PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv
    """
    inp = Path(inp or os.environ.get("TB_INPUT", "/kaggle/input"))
    if not inp.exists():
        raise FileNotFoundError(f"{inp} tidak ada")

    csvs = sorted(inp.rglob("PADCHEST_chest_x_ray_images_labels_*.csv"))
    if not csvs:
        isi = sorted(p.name for p in inp.iterdir())
        raise FileNotFoundError(
            f"label PadChest tidak ditemukan di {inp}. Isi: {isi}")

    # folder gambar: cari yang memuat banyak .png dan namanya mengandung 'images'
    kandidat = [p for p in inp.rglob("images*") if p.is_dir()
                and p.name.lower().startswith("images")]
    kandidat = sorted(kandidat, key=lambda p: -sum(1 for _ in p.glob("*.png")))
    if not kandidat:
        raise FileNotFoundError("folder images-224 tidak ditemukan")

    return kandidat[0], csvs[0]


# --------------------------------------------------------------------------
# indeks dari laporan
# --------------------------------------------------------------------------

def _label(b: dict) -> list[str]:
    return [x.strip().lower() for x in re.findall(r"'([^']*)'", b.get("Labels") or "")]


def _frontal(b: dict) -> bool:
    return (b.get("Projection") or "").strip().lower() in FRONTAL


def indeks_padchest(csv_path: Path, img_dir: Path, frontal_only: bool = True,
                    cek_berkas: bool = True) -> list[dict]:
    """Daftar {'path', 'asli', 'pasien'} dari label laporan.

    cek_berkas: pastikan PNG-nya benar-benar ada sebelum dipakai. Kalau dataset
    dilampirkan sebagian, citra yang hilang akan dibuang di sini, bukan gagal
    saat prediksi.
    """
    csv.field_size_limit(10 ** 9)
    baris = []
    hilang = 0
    with open(csv_path, encoding="utf-8", newline="") as f:
        for b in csv.DictReader(f):
            lab = _label(b)
            if "tuberculosis" in lab:
                y = 1
            elif lab == ["normal"]:
                y = 0
            else:
                continue
            if frontal_only and not _frontal(b):
                continue
            p = img_dir / (b.get("ImageID") or "")
            if cek_berkas and not p.exists():
                hilang += 1
                continue
            baris.append({"path": p, "asli": y,
                          "pasien": b.get("PatientID") or "",
                          "label": ", ".join(lab)})
    if hilang:
        print(f"catatan: {hilang} citra tidak ada di folder gambar, dilewati")
    return baris


# --------------------------------------------------------------------------
# sampel
# --------------------------------------------------------------------------

def pilih_sampel(baris: list[dict], n: int, n_tb: int | None, mode: str,
                 seed: int) -> list[dict]:
    """Mode 'seimbang' memaksa n_tb citra TB; TB hanya 164, jadi ini yang wajar."""
    if mode not in MODE_VALID:
        raise ValueError(f"MODE harus salah satu dari {MODE_VALID}, bukan {mode!r}")
    rng = np.random.default_rng(seed)

    def ambil(pool, k):
        k = min(k, len(pool))
        if k <= 0:
            return []
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in idx]

    if mode == "seimbang":
        tb = [x for x in baris if x["asli"] == 1]
        nm = [x for x in baris if x["asli"] == 0]
        n_tb = n // 2 if n_tb is None else min(n_tb, n)
        return ambil(tb, n_tb) + ambil(nm, n - n_tb)
    if mode == "acak":
        return ambil(baris, n)
    return ambil(baris, max(n, PINDAI_SALAH))


# --------------------------------------------------------------------------
# alur utama
# --------------------------------------------------------------------------

def jalankan(det, inp: Path | None = None, n: int = 100, n_tb: int | None = None,
             mode: str = "seimbang", n_kol: int = 10, seed: int = 42,
             keluaran: Path | str | None = None, tampil: bool = True,
             verbose: bool = True, cam: bool = True) -> dict:
    import matplotlib.pyplot as plt

    img_dir, csv_path = cari_padchest(inp)
    semua = indeks_padchest(csv_path, img_dir)
    n_tb_tersedia = sum(1 for x in semua if x["asli"] == 1)
    if verbose:
        print(f"PadChest (frontal): {len(semua)} citra ({n_tb_tersedia} TB, "
              f"{len(semua) - n_tb_tersedia} normal)")
        print(f"  gambar: {img_dir}")
        print(f"  label : {csv_path.name}")

    sampel = pilih_sampel(semua, n, n_tb, mode, seed)
    hasil = []
    for s in sampel:
        r = det.predict(s["path"], tampil=False)
        hasil.append({"path": s["path"], "asli": int(s["asli"]),
                      "tebak": int(r["prob_tb"] >= det.ambang),
                      "prob": float(r["prob_tb"]), "pasien": s["pasien"]})

    if mode == "salah":
        hasil = [h for h in hasil if h["asli"] != h["tebak"]][:n]
        if verbose:
            print(f"citra salah tebak yang ditampilkan: {len(hasil)}")

    hasil.sort(key=lambda h: (-h["tebak"], -h["asli"], h["path"].name))

    r = ringkas(hasil)
    if verbose:
        print()
        print(f"dari {r['n']} citra yang ditampilkan:")
        print(f"  TB benar   (TP) {r['tp']:3d} | TB terlewat (FN) {r['fn']:3d}")
        print(f"  Normal benar(TN) {r['tn']:3d} | alarm palsu (FP) {r['fp']:3d}")
        print(f"  sensitivitas {r['sensitivitas']:.3f} | spesifisitas {r['spesifisitas']:.3f}")
        print("catatan: ini sampel tampilan, bukan metrik resmi")
        print("catatan: label 'normal' = laporan hanya menyebut normal, "
              "bukan hasil verifikasi ulang")

    if cam:
        tambah_cam(det, hasil, verbose=verbose)

    fig = gambar_grid(det, hasil, f"{mode}", n_kol, judul="PadChest", cam=cam)

    if keluaran is None:
        work = Path(getattr(det, "cache", "/kaggle/working")).parent
        keluaran = work / "out" / "contoh_padchest.png"
    keluaran = Path(keluaran)
    keluaran.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(keluaran, dpi=130, bbox_inches="tight")
    if verbose:
        print(f"gambar disimpan: {keluaran}")

    if tampil:
        plt.show()
    plt.close(fig)

    return {**r, "mode": mode, "gambar": str(keluaran), "baris": hasil}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grid contoh prediksi pada PadChest.")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-tb", type=int, default=None)
    ap.add_argument("--mode", default="seimbang", choices=MODE_VALID)
    ap.add_argument("--kolom", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--keluaran", default=None)
    ap.add_argument("--tanpa-tampil", action="store_true")
    ap.add_argument("--tanpa-cam", action="store_true")
    a = ap.parse_args(argv)

    from infer import Detektor
    det = Detektor(cache=Path(a.cache) if a.cache else None)
    r = jalankan(det, inp=Path(a.input) if a.input else None, n=a.n, n_tb=a.n_tb,
                 mode=a.mode, n_kol=a.kolom, seed=a.seed,
                 keluaran=a.keluaran, tampil=not a.tanpa_tampil,
                 cam=not a.tanpa_cam)
    print(f"selesai: {r['gambar']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
