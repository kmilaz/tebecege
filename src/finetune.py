"""Fine-tune ResNet50 untuk TB, dengan protokol uji yang jujur.

Berbeda dari `tb_pipeline.py` yang memakai backbone beku + global average pooling
(sehingga yang tertangkap terutama tekstur global), skrip ini membuka blok terakhir
backbone dan melatihnya dengan augmentasi yang menyerang jalan pintas akuisisi:
flip, rotasi, zoom, translasi, kontras, brightness, dan kompresi JPEG acak.

Protokol:

* latih pada cache pipeline (QUB+PK), validasi memakai split validasi gabungan;
* bobot sampel dibuat seimbang per sel `sumber x kelas`, supaya PK (83% TB) dan
  QUB (83% normal) tidak saling mendominasi;
* uji luar TBX11K dibagi dua: separuh untuk **kalibrasi ambang** (Youden),
  separuh untuk **uji**. Ambang tidak pernah dipilih dari data uji.

Butuh cache dari `tb_pipeline.py` (imgs.npy, labels.npy, split.npz, meta.csv).

    python src/finetune.py
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)

SEED = 42
IMG = 224
WORK = Path(os.environ.get("TB_WORK", "/kaggle/working"))
QUICK = os.environ.get("TB_QUICK", "0") == "1"
SEG = os.environ.get("TB_LUNG_SEGMENT", "0") == "1"
SUFFIX = ("_quick" if QUICK else "") + ("_seg" if SEG else "")
CACHE = WORK / f"cache{SUFFIX}"
OUT = WORK / f"out{SUFFIX}"
INPUT = Path(os.environ.get("TB_INPUT", "/kaggle/input"))

EPOCHS = int(os.environ.get("TB_EPOCHS", "12"))
BATCH = 32
LR = float(os.environ.get("TB_LR", "1e-4"))
UNFREEZE = 30          # jumlah layer terakhir backbone yang dibuka

tf.random.set_seed(SEED)
np.random.seed(SEED)


def metrik(y_true, score, thr=0.5):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return dict(akurasi=accuracy_score(y_true, pred),
                balanced_acc=balanced_accuracy_score(y_true, pred),
                sensitivitas=sens, spesifisitas=spec,
                f1_tb=f1_score(y_true, pred, zero_division=0),
                auc=roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan)


def muat_cache():
    X = np.load(CACHE / "imgs.npy")
    y = np.load(CACHE / "labels.npy")
    z = np.load(CACHE / "split.npz")
    meta = pd.read_csv(CACHE / "meta.csv")
    assert len(X) == len(y) == len(meta), "cache tidak sejajar"
    return X, y, z["tr"], z["va"], z["te"], meta


def muat_tbx11k():
    """Citra TBX11K langsung dari disk (tb vs health), lalu dibagi kalibrasi/uji."""
    folder = [p for p in INPUT.rglob("tb") if p.is_dir() and any(p.rglob("*.png"))]
    if not folder:
        raise FileNotFoundError(
            "Folder TBX11K 'tb' tidak ditemukan. Isi /kaggle/input: "
            f"{sorted(p.name for p in INPUT.iterdir())}")
    root = folder[0].parent

    jalur, label = [], []
    for nama, lab in [("tb", 1), ("health", 0)]:
        for sub in sorted(p for p in root.rglob(nama) if p.is_dir()):
            berkas = sorted(list(sub.glob("*.png")) + list(sub.glob("*.jpg")))
            if berkas:
                jalur += [str(f) for f in berkas]
                label += [lab] * len(berkas)

    y = np.array(label, dtype=np.int64)
    assert (y == 1).sum() == 800 and (y == 0).sum() == 3800, f"TBX11K tidak lengkap: {np.bincount(y)}"

    rng = np.random.default_rng(SEED)
    kal, uji = [], []
    for k in (0, 1):
        idx = np.where(y == k)[0]
        rng.shuffle(idx)
        potong = len(idx) // 2
        kal += list(idx[:potong])
        uji += list(idx[potong:])
    return np.array(jalur), y, np.array(kal), np.array(uji)


def baca_citra(jalur):
    def satu(p):
        g = tf.io.read_file(p)
        g = tf.image.decode_image(g, channels=1, expand_animations=False)
        g = tf.image.resize(g, (IMG, IMG), method="area")
        return tf.cast(g, tf.uint8)
    return np.stack([satu(p).numpy() for p in jalur])


def ke_model(x):
    x = tf.cast(x, tf.float32)
    if len(x.shape) == 3:                     # layer augmentasi membuang dimensi kanal
        x = tf.expand_dims(x, -1)
    if x.shape[-1] == 1:
        x = tf.repeat(x, 3, axis=-1)
    return tf.keras.applications.resnet50.preprocess_input(x)


augmentasi = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomContrast(0.15),
    tf.keras.layers.RandomBrightness(0.15),   # layer ini hanya menerima -1..1; input diskalakan dulu
], name="augmentasi")


def jpeg_acak(x, y):
    """Kompresi JPEG acak: menyerang perbedaan kualitas/format antar dataset.

    adjust_jpeg_quality bekerja per citra (H, W[, C]), jadi batch dijalankan
    lewat tf.map_fn - kalau tidak, dimensi batch dibaca sebagai kanal.
    """
    mutu = tf.random.uniform([], 55, 100, dtype=tf.int32)
    x = tf.cast(x, tf.uint8)
    if len(x.shape) == 4:                     # (B, H, W, 1) -> (B, H, W)
        x = x[..., 0]
    def satu(img):
        # adjust_jpeg_quality butuh rank 3 (H, W, C); elemen map_fn masih rank 2
        out = tf.image.adjust_jpeg_quality(tf.expand_dims(img, -1), mutu)
        return tf.squeeze(out, -1)

    x = tf.map_fn(satu, x, fn_output_signature=tf.uint8)
    return tf.expand_dims(tf.cast(x, tf.float32), -1), y


def dataset(X, y, idx, latih: bool, bobot=None):
    x = X[idx]
    yy = y[idx].astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((x, yy))
    if latih:
        ds = ds.shuffle(min(len(idx), 4000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)
    if latih:
        # augmentasi bekerja pada skala 0-1 (batas layer Keras), lalu dikembalikan ke 0-255
        ds = ds.map(lambda a, b: (augmentasi(tf.cast(a, tf.float32) / 255.0) * 255.0, b),
                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.map(jpeg_acak, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda a, b: (ke_model(a), b), num_parallel_calls=tf.data.AUTOTUNE)
    if latih and bobot is not None:
        w = tf.constant(bobot[idx].astype("float32"))
        ds = tf.data.Dataset.zip((ds, tf.data.Dataset.from_tensor_slices(w).batch(BATCH)))
        ds = ds.map(lambda ab, ww: (ab[0], ab[1], ww))
    return ds.prefetch(tf.data.AUTOTUNE)


def bangun_model():
    base = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
    base.trainable = True
    for layer in base.layers[:-UNFREEZE]:
        layer.trainable = False

    inp = tf.keras.Input((IMG, IMG, 3))
    x = base(inp, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out), base



def publikasikan_hasil() -> None:
    """Unggah CSV hasil sebagai dataset privat agar bisa diunduh lewat API dataset."""
    user = os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        r = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True)
        for baris in (r.stdout or "").splitlines():
            if "username" in baris.lower() and ":" in baris:
                user = baris.split(":", 1)[1].strip()
    if not user:
        print("username tidak diketahui - hasil tidak dipublikasikan")
        return

    stage = WORK / "publish_hasil"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for f in OUT.glob("finetune*"):
        shutil.copy2(f, stage / f.name)
    if not any(stage.iterdir()):
        (stage / "kosong.txt").write_text("tidak ada berkas hasil", encoding="utf-8")
    meta = {"title": "TBCege hasil finetune", "id": f"{user}/tebecege-hasil-finetune",
            "licenses": [{"name": "CC0-1.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    for cmd in (["kaggle", "datasets", "create", "-p", str(stage)],
                ["kaggle", "datasets", "version", "-p", str(stage), "-m", "perbarui hasil"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"hasil dipublikasikan ke {meta['id']}")
            return
        print(f"  {cmd[2]} gagal: {((r.stdout or '') + (r.stderr or ''))[-300:]}")
    print("publikasi hasil gagal (tidak fatal)")


def main() -> None:
    X, y, idx_tr, idx_va, idx_te, meta = muat_cache()
    print(f"cache: {X.shape}, latih {len(idx_tr)} validasi {len(idx_va)} uji {len(idx_te)}")

    # bobot seimbang per sel sumber x kelas
    sel = (meta.source.values.astype(str) + "|" + meta.label.values.astype(str))
    unik, hitung = np.unique(sel, return_counts=True)
    peta = {u: len(sel) / (len(unik) * c) for u, c in zip(unik, hitung)}
    bobot = np.array([peta[s] for s in sel], dtype=np.float32)
    print("bobot per sel:", {u: round(peta[u], 2) for u in unik})

    model, base = bangun_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])

    panggilan = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                         patience=int(os.environ.get("TB_PATIENCE", "4")),
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.3, patience=1),
    ]
    t0 = time.time()
    model.fit(dataset(X, y, idx_tr, True, bobot),
              validation_data=dataset(X, y, idx_va, False),
              epochs=EPOCHS, callbacks=panggilan, verbose=2)
    print(f"latih selesai dalam {(time.time() - t0) / 60:.1f} menit")

    hasil = []
    s_va = model.predict(dataset(X, y, idx_va, False), verbose=0).ravel()
    s_te = model.predict(dataset(X, y, idx_te, False), verbose=0).ravel()
    hasil.append({"skema": "uji Kaggle gabungan", **metrik(y[idx_te], s_te)})
    print("uji Kaggle:", {k: round(v, 3) for k, v in metrik(y[idx_te], s_te).items()})

    jalur, y_tbx, kal, uji = muat_tbx11k()
    X_tbx = baca_citra(jalur)
    np.save(WORK / "tbx11k_imgs.npy", X_tbx)
    s_kal = model.predict(dataset(X_tbx, y_tbx, kal, False), verbose=0).ravel()
    s_uji = model.predict(dataset(X_tbx, y_tbx, uji, False), verbose=0).ravel()

    # ambang dipilih HANYA dari separuh kalibrasi TBX11K
    grid = np.unique(np.quantile(s_kal, np.linspace(0.01, 0.99, 199)))
    terbaik, j = 0.5, -1.0
    for t in grid:
        m = metrik(y_tbx[kal], s_kal, t)
        if m["sensitivitas"] + m["spesifisitas"] - 1 > j:
            terbaik, j = float(t), m["sensitivitas"] + m["spesifisitas"] - 1
    print(f"ambang kalibrasi TBX11K = {terbaik:.4f} (J={j:.3f})")

    hasil.append({"skema": "TBX11K @0.5 (tanpa kalibrasi)", **metrik(y_tbx[uji], s_uji, 0.5)})
    hasil.append({"skema": "TBX11K @ambang kalibrasi", **metrik(y_tbx[uji], s_uji, terbaik)})

    df = pd.DataFrame(hasil)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "finetune.csv", index=False)
    print(df.round(3).to_string(index=False))

    (OUT / "finetune_meta.json").write_text(json.dumps(
        {"epochs": EPOCHS, "unfreeze": UNFREEZE, "batch": BATCH, "lr": LR,
         "ambang_tbx": terbaik, "segitiga_j": j}, indent=1), encoding="utf-8")




if __name__ == "__main__":
    import traceback

    try:
        main()
    except Exception:
        jejak = traceback.format_exc()
        print(jejak)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "finetune_error.txt").write_text(jejak, encoding="utf-8")
        raise
    finally:
        try:
            publikasikan_hasil()          # selalu unggah, termasuk saat gagal
        except Exception as e:
            print("publikasi hasil dilewati:", e)
