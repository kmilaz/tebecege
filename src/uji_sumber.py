"""Uji sumber: apakah sinyal TB bertahan tanpa bantuan pencampuran dataset.

Pipeline utama melatih pada gabungan QUB + PK. Karena kelas hampir setara sumber
(QUB 83% normal, PK 83% TB), akurasi gabungan tidak membuktikan apa pun. Skrip ini
memisahkan keduanya:

    dalam sumber   QUB -> QUB, PK -> PK      (ada sinyal TB di dalam satu rumah sakit?)
    lintas sumber  QUB -> PK, PK -> QUB      (bertahan di rumah sakit lain?)

Memakai cache yang sudah ada (`meta.csv`, `labels.npy`, `deep_*.npy`, `hand.npy`),
jadi hanya butuh hitungan detik setelah fitur tersedia.

    python src/uji_sumber.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)

SEED = 42
WORK = Path(os.environ.get("TB_WORK", "/kaggle/working"))
QUICK = os.environ.get("TB_QUICK", "0") == "1"
SEG = os.environ.get("TB_LUNG_SEGMENT", "0") == "1"
SUFFIX = ("_quick" if QUICK else "") + ("_seg" if SEG else "")
CACHE = WORK / f"cache{SUFFIX}"
OUT = WORK / f"out{SUFFIX}"
BACKBONES = ("mobilenetv2", "resnet50", "inceptionv3")


def muat():
    meta = pd.read_csv(CACHE / "meta.csv")
    y = np.load(CACHE / "labels.npy")
    assert len(meta) == len(y), f"meta {len(meta)} baris vs label {len(y)}"

    deep = np.concatenate([np.load(CACHE / f"deep_{b}.npy") for b in BACKBONES], axis=1)
    hand = np.load(CACHE / "hand.npy")
    assert deep.shape[0] == len(y) and hand.shape[0] == len(y), "cache tidak sejajar"

    return meta, y, {"deep (3 backbone)": deep.astype(np.float32),
                     "handcrafted (LBP+Gabor)": hand.astype(np.float32),
                     "hybrid (deep+hand)": np.concatenate([deep, hand], axis=1).astype(np.float32)}


def metrik(y_true, score, thr=0.5, prev=0.01):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev)) if (sens and spec) else np.nan
    npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev) if (sens and spec) else np.nan
    return dict(n=len(y_true), akurasi=accuracy_score(y_true, pred),
                balanced_acc=balanced_accuracy_score(y_true, pred),
                sensitivitas=sens, spesifisitas=spec,
                f1_tb=f1_score(y_true, pred, zero_division=0),
                auc=roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan,
                ppv_1persen=ppv, npv_1persen=npv)


def imbang(meta, y, per_kelas, rng):
    """Ambil `per_kelas` citra tiap kelas supaya akurasi tidak didikte kelas mayoritas."""
    pilih = []
    for k in (0, 1):
        idx = np.where(y == k)[0]
        if len(idx) == 0:
            continue
        pilih.append(rng.choice(idx, size=min(per_kelas, len(idx)), replace=False))
    return np.sort(np.concatenate(pilih))


def main() -> None:
    meta, y, fset = muat()
    sumber = meta.source.values
    rng = np.random.default_rng(SEED)
    baris = []

    print("sebaran sumber x kelas:")
    print(pd.crosstab(meta.source, meta.kelas, margins=True).to_string())

    for nama, F in fset.items():
        # --- dalam sumber: 70/30 stratified ---
        for src in sorted(set(sumber)):
            idx = np.where(sumber == src)[0]
            tr, te = train_test_split(idx, test_size=0.30, stratify=y[idx], random_state=SEED)
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
            m.fit(F[tr], y[tr])
            baris.append({"fitur": nama, "skema": f"dalam sumber ({src})", "latih": len(tr),
                          "uji": len(te), **metrik(y[te], m.predict_proba(F[te])[:, 1])})

        # --- lintas sumber, kelas diseimbangkan di latih dan uji ---
        for a, b in ((("QUB"), ("PK")), (("PK"), ("QUB"))):
            idx_tr_all = np.where(sumber == a)[0]
            idx_te_all = np.where(sumber == b)[0]
            per_tr = min((y[idx_tr_all] == 0).sum(), (y[idx_tr_all] == 1).sum())
            per_te = min((y[idx_te_all] == 0).sum(), (y[idx_te_all] == 1).sum())
            tr = idx_tr_all[imbang(meta.iloc[idx_tr_all], y[idx_tr_all], per_tr, rng)]
            te = idx_te_all[imbang(meta.iloc[idx_te_all], y[idx_te_all], per_te, rng)]
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
            m.fit(F[tr], y[tr])
            baris.append({"fitur": nama, "skema": f"lintas {a}->{b}", "latih": len(tr),
                          "uji": len(te), **metrik(y[te], m.predict_proba(F[te])[:, 1])})

    hasil = pd.DataFrame(baris)
    OUT.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(OUT / "uji_sumber.csv", index=False)

    kolom = ["fitur", "skema", "latih", "uji", "akurasi", "balanced_acc",
             "sensitivitas", "spesifisitas", "auc", "ppv_1persen"]
    print("\nhasil uji sumber:")
    print(hasil[kolom].round(3).to_string(index=False))
    print(f"\ntersimpan di {OUT / 'uji_sumber.csv'}")
    (OUT / "uji_sumber.json").write_text(json.dumps(
        {"fingerprint": (CACHE / "fingerprint.txt").read_text().strip()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
