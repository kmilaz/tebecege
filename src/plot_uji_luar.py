"""Tampilkan contoh prediksi pada data uji luar TBX11K sebagai grid gambar.

Dipakai untuk slide atau lampiran laporan: 100 citra dari sumber yang tidak
pernah dilihat model, ditandai benar (hijau) atau salah (merah), lengkap dengan
label asli, tebakan, dan probabilitasnya.

Sumber hanya folder `tb/` (label 1) dan `health/` (label 0). Folder `sick/`
(sakit tapi bukan TB) dan `test/` (tanpa ground truth) sengaja dilewati, sama
seperti di `tb_pipeline.py`.

Pemakaian di notebook, setelah `Detektor` siap:

    from plot_uji_luar import jalankan
    hasil = jalankan(det, n=100, mode="seimbang")

Atau dari shell:

    python src/plot_uji_luar.py --n 100 --mode salah --keluaran out/contoh.png

Angka sensitivitas/spesifisitas yang dicetak hanya berlaku untuk citra yang
ditampilkan. Metrik resmi uji luar ada di `out/uji_luar_tbx11k.csv` (4.600 citra).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

MODE_VALID = ("seimbang", "acak", "salah")
PINDAI_SALAH = 400          # jumlah citra yang diprediksi pada mode "salah"


# --------------------------------------------------------------------------
# pencarian dataset
# --------------------------------------------------------------------------

def cari_mount_tbx(inp: Path | None = None) -> list[Path]:
    """Folder mount TBX11K di bawah /kaggle/input, tahan layout lama dan baru.

    Layout baru menaruh lampiran di /kaggle/input/datasets/<owner>/<slug>/, jadi
    iterdir() di tingkat pertama hanya melihat ['datasets'].
    """
    inp = Path(inp or os.environ.get("TB_INPUT", "/kaggle/input"))
    if not inp.exists():
        raise FileNotFoundError(f"{inp} tidak ada")

    cands = {p.resolve() for p in inp.rglob("TBX11K") if p.is_dir()}
    if not cands:
        cands = {p.resolve() for p in inp.rglob("*")
                 if p.is_dir() and "tbx11k" in p.name.lower()}
    if not cands:
        isi = sorted(p.name for p in inp.iterdir())
        raise FileNotFoundError(f"TBX11K tidak ditemukan. Isi {inp}: {isi}")

    # buang mount yang bersarang di dalam mount lain, supaya tidak dihitung dua kali
    return sorted(p for p in cands if not any(q != p and q in p.parents for q in cands))


def indeks_tbx(mounts: list[Path]) -> list[tuple[Path, int]]:
    """[(path, label)] dari folder tb/ dan health/ saja."""
    baris, dilihat = [], set()
    for d in mounts:
        for folder, label in (("tb", 1), ("health", 0)):
            for f in sorted(p for p in d.rglob(folder) if p.is_dir()):
                for p in sorted(list(f.rglob("*.png")) + list(f.rglob("*.jpg"))):
                    kunci = str(p.resolve())
                    if kunci in dilihat:
                        continue
                    dilihat.add(kunci)
                    baris.append((p, label))
    return baris


# --------------------------------------------------------------------------
# sampel
# --------------------------------------------------------------------------

def pilih_sampel(semua: list[tuple[Path, int]], n: int, n_tb: int | None,
                 mode: str, seed: int) -> list[tuple[Path, int]]:
    """Ambil n citra. Mode 'seimbang' memaksa n_tb citra TB (bawaan n//2).

    Proporsional mengikuti dataset (17% TB) akan menampilkan sangat sedikit
    kasus TB, padahal itu yang ingin diperlihatkan.
    """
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
        tb = [x for x in semua if x[1] == 1]
        nm = [x for x in semua if x[1] == 0]
        n_tb = n // 2 if n_tb is None else min(n_tb, n)
        return ambil(tb, n_tb) + ambil(nm, n - n_tb)
    if mode == "acak":
        return ambil(semua, n)
    return ambil(semua, max(n, PINDAI_SALAH))       # disaring setelah prediksi


# --------------------------------------------------------------------------
# prediksi dan ringkasan
# --------------------------------------------------------------------------

def prediksi(det, sampel: list[tuple[Path, int]]) -> list[dict]:
    baris = []
    for p, y in sampel:
        r = det.predict(p, tampil=False)
        baris.append({"path": p, "asli": int(y),
                      "tebak": int(r["prob_tb"] >= det.ambang),
                      "prob": float(r["prob_tb"])})
    return baris


def ringkas(baris: list[dict]) -> dict:
    tp = sum(1 for h in baris if h["asli"] == 1 and h["tebak"] == 1)
    fn = sum(1 for h in baris if h["asli"] == 1 and h["tebak"] == 0)
    fp = sum(1 for h in baris if h["asli"] == 0 and h["tebak"] == 1)
    tn = sum(1 for h in baris if h["asli"] == 0 and h["tebak"] == 0)
    return {
        "n": len(baris), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "sensitivitas": tp / (tp + fn) if (tp + fn) else float("nan"),
        "spesifisitas": tn / (tn + fp) if (tn + fp) else float("nan"),
        "disebut_tb": tp + fp,
        "disebut_normal": tn + fn,
    }


# --------------------------------------------------------------------------
# gambar
# --------------------------------------------------------------------------

def tambah_cam(det, baris: list[dict], verbose: bool = True) -> list[dict]:
    """Hitung CAM untuk setiap baris dan simpan di h['cam'].

    CAM hanya tersedia untuk model yang punya jalur ResNet50. Kalau model
    terpilih handcrafted, atau backbone gagal dimuat, grid tetap jalan tanpa
    heatmap: lebih baik kehilangan satu panel daripada seluruh sel gagal.
    """
    n_ok = 0
    for h in baris:
        try:
            h["cam"] = det.cam(det.praproses(h["path"]))
            n_ok += 1
        except Exception as e:                      # noqa: BLE001
            h["cam"] = None
            if verbose and n_ok == 0:
                print(f"  CAM dilewati: {type(e).__name__}: {str(e)[:90]}")
                break
    if verbose and n_ok:
        print(f"  CAM dihitung untuk {n_ok}/{len(baris)} citra")
    return baris


def gambar_grid(det, baris: list[dict], mode: str, n_kol: int = 10,
                judul: str = "TBX11K", cam: bool = True, alpha: float = 0.45):
    """Grid citra dengan bingkai hijau (benar) / merah (salah).

    cam=True menumpuk heatmap CAM di atas citra (butuh h['cam'], lihat
    tambah_cam()). Dengan 10 kolom, overlay dipakai alih-alih panel
    berdampingan supaya tiap kotak tetap cukup besar untuk dinilai.
    """
    import matplotlib.pyplot as plt

    pakai_cam = cam and any(h.get("cam") is not None for h in baris)

    n = len(baris)
    n_baris = max(1, int(np.ceil(n / n_kol)))
    fig, axes = plt.subplots(n_baris, n_kol,
                             figsize=(1.9 * n_kol, 2.15 * n_baris), squeeze=False)

    for k, h in enumerate(baris):
        ax = axes[k // n_kol][k % n_kol]
        img = det.praproses(h["path"])
        ax.imshow(img, cmap="gray")
        if pakai_cam and h.get("cam") is not None:
            import cv2
            ax.imshow(cv2.resize(h["cam"], img.shape[::-1]), cmap="jet", alpha=alpha)
        # sumbu dimatikan per bagian, bukan lewat axis("off"): itu ikut
        # menyembunyikan spines sehingga bingkai penanda benar/salah hilang
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(length=0)
        benar = h["asli"] == h["tebak"]
        warna = "#2e7d32" if benar else "#c62828"
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(warna)
            s.set_linewidth(3)
        # tanda ✓/✗ di depan label: dengan CAM aktif, merah pada heatmap berarti
        # aktivasi tinggi, bukan prediksi salah. Jangan bergantung warna saja.
        tanda = "✓" if benar else "✗"
        ax.set_title(f"{tanda}{'TB' if h['asli'] else 'N'}→{'TB' if h['tebak'] else 'N'}"
                     f"  {h['prob']:.2f}", fontsize=7, color=warna, pad=2)

    for k in range(n, n_baris * n_kol):             # kotak sisa
        axes[k // n_kol][k % n_kol].axis("off")

    ekor = " | CAM ResNet50" if pakai_cam else ""
    fig.suptitle(f"{judul}, {n} contoh | hijau benar, merah salah | mode {mode}{ekor}",
                 fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# --------------------------------------------------------------------------
# alur utama
# --------------------------------------------------------------------------

def jalankan(det, inp: Path | None = None, n: int = 100, n_tb: int | None = None,
             mode: str = "seimbang", n_kol: int = 10, seed: int = 42,
             keluaran: Path | str | None = None, tampil: bool = True,
             verbose: bool = True, cam: bool = True) -> dict:
    """Prediksi n citra TBX11K, gambar grid, kembalikan ringkasan.

    keluaran : path PNG tujuan. Bawaan <work>/out/contoh_uji_luar.png.
    tampil   : tampilkan figure di notebook.
    cam      : hitung dan tumpuk CAM ResNet50 di tiap kotak. Dimatikan otomatis
               kalau model terpilih tidak punya jalur ResNet50.
    """
    import matplotlib.pyplot as plt

    mounts = cari_mount_tbx(inp)
    semua = indeks_tbx(mounts)
    n_tb_tersedia = sum(1 for _, y in semua if y == 1)
    if verbose:
        print(f"TBX11K: {len(semua)} citra ({n_tb_tersedia} TB, "
              f"{len(semua) - n_tb_tersedia} normal) dari {len(mounts)} mount")

    sampel = pilih_sampel(semua, n, n_tb, mode, seed)
    baris = prediksi(det, sampel)

    if mode == "salah":
        baris = [h for h in baris if h["asli"] != h["tebak"]][:n]
        if verbose:
            print(f"citra salah tebak yang ditampilkan: {len(baris)}")

    # dikelompokkan menurut hasil deteksi: disebut TB dulu, TB asli lebih dulu
    baris.sort(key=lambda h: (-h["tebak"], -h["asli"], h["path"].name))

    r = ringkas(baris)
    if verbose:
        print()
        print(f"dari {r['n']} citra yang ditampilkan:")
        print(f"  TB benar   (TP) {r['tp']:3d} | TB terlewat (FN) {r['fn']:3d}")
        print(f"  Normal benar(TN) {r['tn']:3d} | alarm palsu (FP) {r['fp']:3d}")
        print(f"  sensitivitas {r['sensitivitas']:.3f} | spesifisitas {r['spesifisitas']:.3f}")
        print(f"  disebut TB: {r['disebut_tb']} | disebut normal: {r['disebut_normal']}")
        print("catatan: ini sampel tampilan, bukan metrik resmi uji luar "
              "(lihat out/uji_luar_tbx11k.csv)")

    if cam:
        tambah_cam(det, baris, verbose=verbose)

    fig = gambar_grid(det, baris, mode, n_kol, cam=cam)

    if keluaran is None:
        work = Path(getattr(det, "cache", "/kaggle/working")).parent
        keluaran = work / "out" / "contoh_uji_luar.png"
    keluaran = Path(keluaran)
    keluaran.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(keluaran, dpi=130, bbox_inches="tight")
    if verbose:
        print(f"gambar disimpan: {keluaran}")

    if tampil:
        plt.show()
    plt.close(fig)

    return {**r, "mode": mode, "gambar": str(keluaran), "baris": baris}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grid contoh prediksi pada TBX11K.")
    ap.add_argument("--n", type=int, default=100, help="jumlah citra ditampilkan")
    ap.add_argument("--n-tb", type=int, default=None, help="jumlah citra TB (mode seimbang)")
    ap.add_argument("--mode", default="seimbang", choices=MODE_VALID)
    ap.add_argument("--kolom", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", default=None, help="akar dataset (bawaan /kaggle/input)")
    ap.add_argument("--cache", default=None, help="folder cache fitur")
    ap.add_argument("--keluaran", default=None, help="path PNG tujuan")
    ap.add_argument("--tanpa-tampil", action="store_true", help="jangan plt.show()")
    ap.add_argument("--tanpa-cam", action="store_true",
                    help="jangan hitung/tampilkan heatmap CAM")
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
