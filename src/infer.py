"""Prediksi satu citra rontgen dada dengan model pipeline TBCege.

Pipeline (`src/tb_pipeline.py`) berjalan sebagai satu skrip utuh: ia melatih,
mengevaluasi, lalu selesai. Skrip ini memakai ulang hasilnya tanpa mengulang
ekstraksi fitur 7.172 citra, karena semua fitur sudah tersimpan di cache:

    cache/labels.npy, cache/split.npz, cache/hand.npy, cache/deep_<backbone>.npy

Alur:
    1. muat fitur cache + split, latih ulang LR pada bagian latih (hitungan detik)
    2. pilih set fitur terbaik menurut AUC validasi, sama seperti pipeline
    3. ambil ambang operasional dari out/threshold.csv (baris Youden)
    4. untuk citra baru: praproses identik pipeline -> fitur -> probabilitas TB
    5. opsional CAM ResNet50 untuk melihat area yang mendorong keputusan

Pemakaian di Kaggle (sesi yang sama setelah pipeline jalan):

    from infer import Detektor
    d = Detektor()
    d.predict("/kaggle/working/citra.png")

Atau dari shell:

    python src/infer.py /kaggle/working/citra.png --tanpa-cam

Catatan penting: angka probabilitas hanya bermakna untuk citra dengan karakter
akuisisi mirip data latih. Uji luar TBX11K di README menunjukkan model ini tidak
menggeneralisasi ke rumah sakit lain (sensitivitas 3-5%).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

IMG = 224
NAMES = ("mobilenetv2", "resnet50", "inceptionv3")
SEED = 42

_APLIKASI = {
    "mobilenetv2": ("MobileNetV2", "mobilenet_v2"),
    "resnet50": ("ResNet50", "resnet50"),
    "inceptionv3": ("InceptionV3", "inception_v3"),
}


# --------------------------------------------------------------------------
# cache dan model
# --------------------------------------------------------------------------

def cari_cache(work: Path | None = None) -> Path:
    """Folder cache fitur. Urutan: TB_CACHE, TB_WORK/cache, TB_WORK/cache_quick."""
    env = os.environ.get("TB_CACHE")
    if env:
        p = Path(env)
        if (p / "hand.npy").exists():
            return p
    work = Path(work or os.environ.get("TB_WORK", "/kaggle/working"))
    for nama in ("cache", "cache_quick"):
        p = work / nama
        if (p / "hand.npy").exists():
            return p
    raise FileNotFoundError(
        f"cache fitur tidak ditemukan di {work}. Jalankan src/tb_pipeline.py dulu, "
        "atau set TB_CACHE ke folder cache."
    )


def baca_ambang(out_dir: Path) -> tuple[float, str]:
    """Ambang operasional dari out/threshold.csv.

    Pipeline menulis dua baris: ambang pra-registrasi (0,5) dan ambang Youden dari
    data validasi. Yang dipakai di sini baris terakhir, yaitu Youden, karena itulah
    titik operasi yang dilaporkan. Kalau berkasnya tidak ada, pakai 0,5.
    """
    p = out_dir / "threshold.csv"
    if not p.exists():
        return 0.5, "bawaan 0,5 (out/threshold.csv tidak ada)"
    try:
        import pandas as pd
        df = pd.read_csv(p)
        return float(df.iloc[-1]["threshold"]), f"out/threshold.csv baris ke-{len(df)}"
    except Exception as e:                       # noqa: BLE001 - apa pun, jangan gagal
        return 0.5, f"bawaan 0,5 (threshold.csv tidak terbaca: {type(e).__name__})"


def lbp_gabor(img_u8: np.ndarray) -> np.ndarray:
    """LBP 4x4 grid (160 dim) + Gabor 4 orientasi x 2 frekuensi (16 dim).

    Harus sama persis dengan src/tb_pipeline.py: kalau cara hitungnya beda,
    vektornya tidak cocok dengan model yang dilatih di sana.
    """
    from skimage.feature import local_binary_pattern
    from skimage.filters import gabor_kernel

    lbp = local_binary_pattern(img_u8, 8, 1, method="uniform")
    h, w = lbp.shape
    gh, gw = h // 4, w // 4
    bagian = []
    for i in range(4):
        for j in range(4):
            patch = lbp[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            hist, _ = np.histogram(patch, bins=np.arange(0, 11), range=(0, 10),
                                   density=True)
            bagian.append(hist)

    g = img_u8.astype("float32") / 255.0
    gab = []
    for t in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for fr in (0.1, 0.25):
            k = gabor_kernel(frequency=fr, theta=t)
            re = cv2.filter2D(g, cv2.CV_32F, np.real(k), borderType=cv2.BORDER_REFLECT)
            im = cv2.filter2D(g, cv2.CV_32F, np.imag(k), borderType=cv2.BORDER_REFLECT)
            mag = np.sqrt(re ** 2 + im ** 2)
            gab += [float(mag.mean()), float(mag.std())]

    return np.concatenate([np.concatenate(bagian), np.array(gab)])


class Detektor:
    """Model siap pakai: fitur dari cache, LR dilatih ulang, ambang dari pipeline."""

    def __init__(self, cache: Path | None = None, out_dir: Path | None = None,
                 verbose: bool = True):
        self.cache = Path(cache) if cache else cari_cache()
        if not (self.cache / "hand.npy").exists():
            raise FileNotFoundError(
                f"cache fitur tidak ditemukan di {self.cache}. Jalankan "
                "src/tb_pipeline.py dulu, atau set TB_CACHE ke folder cache."
            )
        work = self.cache.parent
        self.out = Path(out_dir) if out_dir else work / "out"
        self.verbose = verbose

        self.y = np.load(self.cache / "labels.npy")
        self.deep = [np.load(self.cache / f"deep_{n}.npy") for n in NAMES]
        self.hand = np.load(self.cache / "hand.npy")
        z = np.load(self.cache / "split.npz")
        self.idx_tr, self.idx_va = z["tr"], z["va"]

        self.fsets = {
            "deep (3 backbone)": np.concatenate(self.deep, axis=1),
            "handcrafted (LBP+Gabor)": self.hand,
            "hybrid (deep+hand)": np.concatenate([np.concatenate(self.deep, axis=1),
                                                  self.hand], axis=1),
        }
        self.model, self.nama_fitur = self._latih()
        self.ambang, self.sumber_ambang = baca_ambang(self.out)
        self._gap: dict = {}
        self._base: dict = {}
        self._prep: dict = {}
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if self.verbose:
            print(f"cache   : {self.cache}")
            print(f"latih   : {len(self.idx_tr)} citra | validasi {len(self.idx_va)}")
            print(f"model   : {self.nama_fitur} + LR")
            print(f"ambang  : {self.ambang:.4f} ({self.sumber_ambang})")

    def _skor_validasi(self, m, F) -> float:
        """AUC validasi. -inf kalau validasi hanya berisi satu kelas.

        Split di pipeline stratified, jadi kasus ini normalnya tidak terjadi. Tapi
        roc_auc_score mengembalikan NaN di situ, dan NaN membuat max() memilih
        model secara acak - lebih baik ditandai eksplisit.
        """
        va = self.idx_va
        if len(np.unique(self.y[va])) < 2:
            return float("-inf")
        return float(roc_auc_score(self.y[va], m.predict_proba(F[va])[:, 1]))

    def _latih(self):
        hasil = {}
        for nama, F in self.fsets.items():
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=3000, C=1.0,
                                                 class_weight="balanced"))
            m.fit(F[self.idx_tr], self.y[self.idx_tr])
            auc = self._skor_validasi(m, F)
            hasil[nama] = (m, auc)
            if self.verbose:
                tampil = "n/a (validasi satu kelas)" if auc == float("-inf") else f"{auc:.4f}"
                print(f"  {nama:24s} AUC validasi {tampil}")
        terbaik = max(hasil, key=lambda k: hasil[k][1])
        return hasil[terbaik][0], terbaik

    # ----------------------------------------------------------------------
    # backbone ImageNet, dimuat hanya kalau benar-benar dipakai
    # ----------------------------------------------------------------------

    def _siapkan_backbone(self):
        if self._gap:
            return
        import tensorflow as tf
        for nama, (ctor_name, prep_name) in _APLIKASI.items():
            ctor = getattr(tf.keras.applications, ctor_name)
            prep = getattr(tf.keras.applications, prep_name).preprocess_input
            base = ctor(weights="imagenet", include_top=False, input_shape=(IMG, IMG, 3))
            base.trainable = False
            gap = tf.keras.Model(base.input,
                                 tf.keras.layers.GlobalAveragePooling2D()(base.output))
            self._gap[nama], self._base[nama], self._prep[nama] = gap, base, prep
        if self.verbose:
            print("backbone ImageNet siap")

    # ----------------------------------------------------------------------
    # praproses dan fitur, identik dengan src/tb_pipeline.py
    # ----------------------------------------------------------------------

    def praproses(self, path, size: int = IMG) -> np.ndarray:
        g = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if g is None:
            raise ValueError(f"gagal membaca {path}")
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        if g.dtype != np.uint8:
            g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return self._clahe.apply(cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA))

    @staticmethod
    def _as3(img_u8: np.ndarray) -> np.ndarray:
        return np.repeat(img_u8[None, ..., None], 3, axis=-1).astype("float32")

    def fitur(self, img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._siapkan_backbone()
        d = np.concatenate([self._gap[n].predict(self._prep[n](self._as3(img_u8)),
                                                verbose=0)[0] for n in NAMES])
        return d, lbp_gabor(img_u8)

    def _vektor(self, d: np.ndarray, h: np.ndarray) -> np.ndarray:
        return {"deep (3 backbone)": d,
                "handcrafted (LBP+Gabor)": h,
                "hybrid (deep+hand)": np.concatenate([d, h])}[self.nama_fitur][None]

    # ----------------------------------------------------------------------
    # CAM
    # ----------------------------------------------------------------------

    def cam(self, img_u8: np.ndarray) -> np.ndarray:
        """Peta aktivasi ResNet50 berbobot koefisien LR (skala fitur asli)."""
        if self.nama_fitur == "handcrafted (LBP+Gabor)":
            raise ValueError("model handcrafted tidak punya jalur ResNet50 untuk CAM")
        lr = self.model.named_steps["logisticregression"]
        sc = self.model.named_steps["standardscaler"]
        off = self.deep[0].shape[1]
        dim = self.deep[1].shape[1]
        coef = lr.coef_[0][off:off + dim] / sc.scale_[off:off + dim]

        self._siapkan_backbone()
        fm = self._base["resnet50"].predict(
            self._prep["resnet50"](self._as3(img_u8)), verbose=0)[0]
        peta = np.maximum(np.tensordot(fm, coef, axes=([2], [0])), 0)
        return peta / (peta.max() + 1e-8)

    # ----------------------------------------------------------------------
    # prediksi
    # ----------------------------------------------------------------------

    def predict(self, path, tampil: bool = True, simpan: bool = False,
                out_dir: Path | None = None) -> dict:
        """Prediksi satu citra.

        tampil : tampilkan gambar + CAM di notebook
        simpan : tulis PNG + JSON ke out/infer/ (bawaan mati, supaya pemakaian
                 berulang tidak diam-diam memenuhi disk)
        """
        img = self.praproses(path)
        d, h = self.fitur(img)
        p = float(self.model.predict_proba(self._vektor(d, h))[0, 1])
        label = "TB" if p >= self.ambang else "Normal"
        yakin = p if label == "TB" else 1 - p

        if self.verbose:
            print(f"berkas : {Path(path).name}")
            print(f"hasil  : {label}")
            print(f"p(TB)  : {p:.4f} | ambang {self.ambang:.4f} | keyakinan {yakin:.1%}")

        hasil = {"path": str(path), "label": label, "prob_tb": round(p, 4),
                 "ambang": round(self.ambang, 4), "model": self.nama_fitur}

        # Gambar dibuat kalau perlu ditampilkan ATAU disimpan. Tanpa ini, mode
        # simpan-saja (mis. dari CLI) tidak akan punya PNG untuk ditulis.
        pakai_cam = self.nama_fitur != "handcrafted (LBP+Gabor)"
        fig = None
        if tampil or simpan:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2 if pakai_cam else 1,
                                   figsize=(8 if pakai_cam else 4, 4.2), squeeze=False)
            ax = ax[0]
            ax[0].imshow(img, cmap="gray")
            ax[0].set_title(f"{label}  p(TB)={p:.3f}", fontsize=10)
            ax[0].axis("off")
            if pakai_cam:
                ax[1].imshow(img, cmap="gray")
                ax[1].imshow(cv2.resize(self.cam(img), (IMG, IMG)), cmap="jet", alpha=0.45)
                ax[1].set_title("CAM ResNet50", fontsize=10)
                ax[1].axis("off")
            plt.tight_layout()
            if tampil:
                plt.show()

        if simpan:
            hasil.update(self._simpan(hasil, fig, path, out_dir))

        if fig is not None:
            import matplotlib.pyplot as plt
            plt.close(fig)

        return hasil

    def _simpan(self, hasil: dict, fig, path, out_dir: Path | None) -> dict:
        """Tulis PNG (citra | CAM) dan JSON (hasil) ke out/infer/.

        Nama berkas memakai timestamp detik supaya tiap unggahan punya rekam
        jejak sendiri dan tidak menimpa yang sebelumnya. Kalau dua prediksi
        jatuh pada detik yang sama, diberi akhiran _2, _3, dst.
        """
        tujuan = Path(out_dir) if out_dir else self.out / "infer"
        tujuan.mkdir(parents=True, exist_ok=True)

        cap = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(path).stem
        dasar, n = f"{cap}_{stem}", 1
        while (tujuan / f"{dasar}.json").exists():
            n += 1
            dasar = f"{cap}_{stem}_{n}"

        catatan = {"waktu": datetime.now().isoformat(timespec="seconds"),
                   "berkas_gambar": None,
                   "berkas_json": str(tujuan / f"{dasar}.json")}

        if fig is not None:
            png = tujuan / f"{dasar}.png"
            fig.savefig(png, dpi=150, bbox_inches="tight")
            catatan["berkas_gambar"] = str(png)

        catatan.update(hasil)
        (tujuan / f"{dasar}.json").write_text(
            json.dumps(catatan, indent=1, ensure_ascii=False), encoding="utf-8")

        if self.verbose:
            print(f"disimpan: {catatan['berkas_json']}")
            if catatan["berkas_gambar"]:
                print(f"          {catatan['berkas_gambar']}")

        return catatan


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prediksi TB dari satu atau beberapa CXR.")
    ap.add_argument("citra", nargs="+", help="berkas citra (png/jpg)")
    ap.add_argument("--cache", default=None, help="folder cache fitur")
    ap.add_argument("--tanpa-cam", action="store_true", help="jangan tampilkan CAM")
    ap.add_argument("--json", action="store_true", help="cetak hasil sebagai JSON")
    ap.add_argument("--tanpa-simpan", action="store_true",
                    help="jangan tulis PNG/JSON ke out/infer/")
    ap.add_argument("--simpan-dir", default=None,
                    help="folder tujuan simpan (bawaan: <cache>/../out/infer)")
    a = ap.parse_args(argv)

    det = Detektor(cache=Path(a.cache) if a.cache else None, verbose=not a.json)
    keluaran = [
        det.predict(p,
                    tampil=not a.tanpa_cam and not a.json,
                    simpan=not a.tanpa_simpan,
                    out_dir=Path(a.simpan_dir) if a.simpan_dir else None)
        for p in a.citra
    ]
    if a.json:
        print(json.dumps(keluaran, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
