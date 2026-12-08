"""Pipeline skrining TB paru: normal vs tuberkulosis pada rontgen dada.

Menggabungkan dua dataset Kaggle (QUB 3.500/700 + PK 514/2.494), dedup SHA-256 + pHash dengan
konfirmasi piksel, CLAHE + resize 224, split stratified 70/15/15, fitur deep dari tiga backbone
ImageNet + LBP/Gabor, lalu LR/SVM/RF dengan metrik, CI bootstrap, CAM, dan uji luar NLM.

Jalankan:  python src/tb_pipeline.py
Variabel lingkungan:
    TB_INPUT   akar dataset        (bawaan /kaggle/input)
    TB_WORK    akar kerja + cache  (bawaan /kaggle/working)
    TB_QUICK   1 = subset cepat untuk uji alur
    TB_LUNG_SEGMENT  1 = crop berdasarkan mask paru yang sudah dibuat
    TB_MASKS   akar mask paru      (bawaan $TB_WORK/masks)
"""

# --- Skrining TB paru dari rontgen dada — gabungan dua dataset Kaggle ------

import os, json, glob, hashlib, random, time, warnings, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import segment_lung
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, balanced_accuracy_score)
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SEED = 42
IMG = 224
QUICK = os.environ.get("TB_QUICK", "0") == "1"   # TB_QUICK=1 -> uji cepat seluruh alur
LUNG_SEGMENT = os.environ.get("TB_LUNG_SEGMENT", "0") == "1"
VARIANT_SUFFIX = ("_quick" if QUICK else "") + ("_seg" if LUNG_SEGMENT else "")

random.seed(SEED)
np.random.seed(SEED)

WORK = Path(os.environ.get("TB_WORK", "/kaggle/working"))
CACHE = WORK / f"cache{VARIANT_SUFFIX}"
OUT = WORK / f"out{VARIANT_SUFFIX}"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

MASK_DIR = Path(os.environ.get("TB_MASKS", str(WORK / "masks")))

import tensorflow as tf
tf.random.set_seed(SEED)
print("TF", tf.__version__, "| numpy", np.__version__, "| cv2", cv2.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
print("QUICK:", QUICK, "| cache:", CACHE)

if hasattr(np, "bitwise_count"):
    popcount = np.bitwise_count
else:                                            # numpy < 2.0
    def popcount(x):
        return np.unpackbits(np.asarray(x, dtype=np.uint64).view(np.uint8)
                             .reshape(-1, 8), axis=1).sum(axis=1)

# --- 1. Indeks berkas dari kedua dataset -----------------------------------

IN = Path(os.environ.get("TB_INPUT", "/kaggle/input"))

def find_dirs(name):
    return sorted(p for p in IN.rglob(name) if p.is_dir())

def collect(folder_map, exts, source):
    rows = []
    for kelas, label in [("Normal", 0), ("Tuberculosis", 1)]:
        for d in find_dirs(folder_map[kelas]):
            for ext in exts:
                for p in sorted(d.glob(f"*.{ext}")):
                    rows.append({"path": str(p), "label": label, "kelas": kelas, "source": source})
    return rows

rows = []
# QUB: .../TB_Chest_Radiography_Database/{Normal,Tuberculosis}/*.png
rows += collect({"Normal": "Normal", "Tuberculosis": "Tuberculosis"}, ["png"], "QUB")
# PK: .../Dataset of Tuberculosis Chest X-rays Images/{Normal Chest X-rays,TB Chest X-rays}/*.jpg
rows += collect({"Normal": "Normal Chest X-rays", "Tuberculosis": "TB Chest X-rays"}, ["jpg", "jpeg"], "PK")

assert rows, "Tidak ada berkas terindeks: dataset belum dilampirkan ke notebook?"
df = pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)
df["size"] = df.path.map(lambda p: os.path.getsize(p))

print("Total terindeks:", len(df))
print(pd.crosstab(df.source, df.kelas, margins=True))
print("\nRasio normal : TB =", round((df.label == 0).sum() / (df.label == 1).sum(), 3), ": 1")

# --- Statistik resolusi per sumber -----------------------------------------

from PIL import Image
for src, g in df.groupby("source"):
    samp = g.sample(min(200, len(g)), random_state=SEED)
    sizes, modes = [], {}
    for p in samp.path:
        with Image.open(p) as im:
            sizes.append(im.size)
            modes[im.mode] = modes.get(im.mode, 0) + 1
    arr = np.array(sizes)
    print(f"{src}: median {int(np.median(arr[:,0]))}x{int(np.median(arr[:,1]))} "
          f"| min {arr.min(0)} max {arr.max(0)} | mode {modes}")

# --- 2. Deduplikasi berlapis — tiga tahap, bukan dua -----------------------

def sha256_of(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bs), b""):
            h.update(chunk)
    return h.hexdigest()

df["sha"] = df.path.map(sha256_of)
n_sha = int(df.duplicated("sha").sum())
d1 = df.drop_duplicates("sha", keep="first").reset_index(drop=True)
print(f"tahap 1 — duplikat byte identik: {n_sha} | sisa: {len(d1)}")

def phash64(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    bits = (d.flatten() > np.median(d.flatten()[1:])).astype(np.uint8)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")

def thumb128(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)

t0 = time.time()
h = np.array([phash64(p) for p in d1.path], dtype=np.uint64)
TH = np.stack([thumb128(p) for p in d1.path])
print(f"pHash + thumbnail untuk {len(d1)} citra dalam {time.time() - t0:.1f} s")

HMAX, CMIN, MMAX = 8, 0.985, 3.0
n = len(d1)
removed = np.zeros(n, bool)
killer = np.full(n, -1, dtype=np.int64)
n_cand = n_reject = 0

for i in range(n):
    if removed[i] or i + 1 >= n:
        continue
    dist = popcount(h[i] ^ h[i + 1:])
    cand = np.where(dist <= HMAX)[0] + (i + 1)
    cand = cand[~removed[cand]]
    n_cand += len(cand)
    if len(cand) == 0:
        continue
    a = TH[i].astype(np.float32).ravel()
    for j in cand:
        b = TH[j].astype(np.float32).ravel()
        if np.corrcoef(a, b)[0, 1] >= CMIN and np.abs(a - b).mean() <= MMAX:
            removed[j] = True
            killer[j] = i
        else:
            n_reject += 1

n_ph = int(removed.sum())
lab = d1.label.values
src = d1.source.values
kidx = np.where(killer >= 0, killer, 0)
conf_label = removed & (lab != lab[kidx])
conf_src = removed & (src != src[kidx])

print(f"tahap 2 — kandidat pHash (Hamming <= {HMAX}): {n_cand} pasang")
print(f"tahap 3 — ditolak pemeriksaan piksel: {n_reject} pasang (over-merge dicegah)")
print(f"          duplikat terkonfirmasi: {n_ph} citra dibuang | sisa: {int((~removed).sum())}")
print(f"  di antaranya label BERBEDA: {int(conf_label.sum())} | sumber BERBEDA: {int(conf_src.sum())}")
print(f"  TOTAL dibuang: {n_sha + n_ph} dari {len(df)}")

# --- rincian per kelas: dari kelas mana citra dibuang ---
sha_mask = df.duplicated("sha", keep="first").values
per_kelas = pd.DataFrame({
    "dibuang SHA-256": df.loc[sha_mask, "kelas"].value_counts(),
    "dibuang pHash terkonfirmasi": d1.loc[removed, "kelas"].value_counts(),
}).reindex(["Normal", "Tuberculosis"]).fillna(0).astype(int)
per_kelas["total dibuang"] = per_kelas.sum(axis=1)
per_kelas["sisa"] = (d1.loc[~removed, "kelas"].value_counts()
                     .reindex(["Normal", "Tuberculosis"]).fillna(0).astype(int))
per_kelas["awal"] = per_kelas["total dibuang"] + per_kelas["sisa"]
per_kelas.to_csv(OUT / "dedup_per_kelas.csv")
print("\nrincian per kelas:")
print(per_kelas.to_string())
print(f"rasio setelah dedup — normal : TB = 1 : "
      f"{per_kelas.loc['Tuberculosis', 'sisa'] / per_kelas.loc['Normal', 'sisa']:.3f}")

print("\nsisa per sumber x kelas:")
print(pd.crosstab(d1.loc[~removed, "source"], d1.loc[~removed, "kelas"], margins=True).to_string())

if conf_label.sum():
    print("\ncontoh duplikat berlabel berbeda (kandidat label salah):")
    for j in np.where(conf_label)[0][:5]:
        print(f"  {d1.path[j]} (label {lab[j]}) ~ {d1.path[killer[j]]} (label {lab[killer[j]]})")

df_clean = d1.loc[~removed, ["path", "label", "kelas", "source", "size"]].reset_index(drop=True)

if QUICK:
    parts = [g.sample(min(len(g), 300), random_state=SEED)
             for _, g in df_clean.groupby(["label", "source"], sort=True)]
    df_clean = pd.concat(parts).sort_values("path").reset_index(drop=True)
    print(f"QUICK: subset {len(df_clean)} citra")

print("\nsetelah dedup:")
print(pd.crosstab(df_clean.source, df_clean.kelas, margins=True))

# --- 3. Praproses: grayscale 8-bit → (crop paru opsional) → resize → CLAHE -

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def load_prep(path, size=IMG, source=None, label=None, mask_stats=None):
    g = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if g is None:
        return None
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:                       # PNG 16-bit -> 8-bit
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if LUNG_SEGMENT:
        if source is None or label is None:
            raise ValueError("source dan label wajib diberikan saat TB_LUNG_SEGMENT=1")
        g = cv2.resize(g, (segment_lung.SIZE, segment_lung.SIZE), interpolation=cv2.INTER_AREA)
        mask_label = "Normal" if int(label) == 0 else "TB"
        mask_file = Path(segment_lung.mask_path(source, mask_label, path, str(MASK_DIR)))
        mask = segment_lung.load_mask(str(MASK_DIR), source, mask_label, path)
        if mask is None:
            if mask_stats is not None:
                reason = "missing" if not mask_file.is_file() else "rejected"
                mask_stats[reason] += 1
        else:
            g = segment_lung.crop_square(g, mask)
            if mask_stats is not None:
                mask_stats["applied"] += 1
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return clahe.apply(g)

def fingerprint(paths, sizes, img_size, tag=""):
    hh = hashlib.sha1()
    hh.update(f"{img_size}|{tag}".encode())
    for p, s in zip(paths, sizes):
        hh.update(f"{p}|{s}".encode())
    return hh.hexdigest()

def preprocessing_fingerprint(frame, tag):
    fp = fingerprint(frame.path, frame["size"], IMG, tag)
    if not LUNG_SEGMENT:
        return fp
    hh = hashlib.sha1(f"{fp}|lung_segment|{MASK_DIR}".encode())
    for r in frame.itertuples():
        mask_label = "Normal" if int(r.label) == 0 else "TB"
        mask_file = Path(segment_lung.mask_path(r.source, mask_label, r.path, str(MASK_DIR)))
        try:
            signature = sha256_of(mask_file)
        except FileNotFoundError:
            signature = "missing"
        hh.update(f"{mask_file}|{signature}".encode())
    return hh.hexdigest()

def report_mask_stats(name, stats):
    if LUNG_SEGMENT:
        print(f"Mask paru [{name}]: dipakai {stats['applied']} | "
              f"tidak ditemukan {stats['missing']} | gagal QC {stats['rejected']}")
        fallback = stats["missing"] + stats["rejected"]
        if fallback:
            print(f"PERINGATAN: {fallback} citra memakai seluruh bidang citra karena mask tidak tersedia/lolos QC.")

FP = preprocessing_fingerprint(df_clean, "clean")
(CACHE / "fingerprint.txt").write_text(FP)
print("fingerprint:", FP[:16], "...")

img_cache, lab_cache = CACHE / "imgs.npy", CACHE / "labels.npy"
meta_cache = CACHE / "imgs_meta.json"

def cache_ok():
    if not (img_cache.exists() and lab_cache.exists() and meta_cache.exists()):
        return False
    meta = json.loads(meta_cache.read_text())
    y_c = np.load(lab_cache)
    return (meta.get("fingerprint") == FP and meta.get("img_size") == IMG
            and meta.get("rows") == len(df_clean) and y_c.shape[0] == len(df_clean))

train_mask_stats = {"applied": 0, "missing": 0, "rejected": 0}
if cache_ok():
    X_img = np.load(img_cache)
    y = np.load(lab_cache)
    if LUNG_SEGMENT:
        meta = json.loads(meta_cache.read_text())
        train_mask_stats.update(meta.get("mask_stats", {}))
    print("cache citra dipakai:", X_img.shape)
else:
    t0 = time.time()
    imgs, labels, kept = [], [], []
    n_total = len(df_clean)
    for i, r in df_clean.iterrows():
        a = load_prep(r.path, source=r.source, label=r.label,
                      mask_stats=train_mask_stats if LUNG_SEGMENT else None)
        if a is not None:
            imgs.append(a); labels.append(r.label); kept.append(i)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n_total} ...")
    X_img = np.stack(imgs)
    y = np.array(labels, dtype=np.int64)
    df_clean = df_clean.loc[kept].reset_index(drop=True)
    print(f"berhasil dibaca: {len(kept)} dari {n_total} | gagal: {n_total - len(kept)}")
    np.save(img_cache, X_img)
    np.save(lab_cache, y)
    meta_cache.write_text(json.dumps({"fingerprint": FP, "img_size": IMG, "rows": int(len(X_img)),
                                      "dims": int(X_img.shape[1]), "tag": "clean",
                                      "mask_stats": train_mask_stats if LUNG_SEGMENT else None}))
    print(f"selesai dalam {time.time() - t0:.1f} s")

report_mask_stats("train", train_mask_stats)
assert len(X_img) == len(y) == len(df_clean), (len(X_img), len(y), len(df_clean))
print(X_img.shape, X_img.dtype, "| positif TB:", int(y.sum()), "| NaN:", bool(np.isnan(X_img.astype(np.float32)).any()))

# --- 4. Split stratified 70/15/15 ------------------------------------------

strata = (df_clean.label.astype(str) + "|" + df_clean.source).values
split_path = CACHE / "split.npz"

idx_all = np.arange(len(df_clean))
idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, stratify=strata, random_state=SEED)
idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50,
                                  stratify=strata[idx_tmp], random_state=SEED)

np.savez(split_path, tr=idx_tr, va=idx_va, te=idx_te, fingerprint=FP)

z = np.load(split_path)
assert z["fingerprint"] == FP, "split tersimpan milik data lain"
assert np.array_equal(np.sort(np.concatenate([z["tr"], z["va"], z["te"]])), idx_all), "split tidak menutup semua data"
assert len(set(z["tr"]) & set(z["va"])) == 0 and len(set(z["tr"]) & set(z["te"])) == 0 \
       and len(set(z["va"]) & set(z["te"])) == 0, "ada indeks yang bocor antar bagian"
print("split dibaca ulang dari", split_path.name, "-> konsisten")

y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]
print(f"latih {len(idx_tr)} | validasi {len(idx_va)} | uji {len(idx_te)}")
print("proporsi TB  -> latih %.3f validasi %.3f uji %.3f" % (y_tr.mean(), y_va.mean(), y_te.mean()))
for nm, idx in [("latih", idx_tr), ("validasi", idx_va), ("uji", idx_te)]:
    tab = pd.crosstab(df_clean.source.values[idx], df_clean.label.values[idx])
    print(f"  {nm}: " + ", ".join(f"{s} normal={r.get(0, 0)} tb={r.get(1, 0)}" for s, r in tab.iterrows()))

# --- 5. Fitur deep: 3 backbone ImageNet, global average pooling ------------

BACKBONES = {
    "mobilenetv2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
    "resnet50":    (tf.keras.applications.ResNet50,    tf.keras.applications.resnet50.preprocess_input),
    "inceptionv3": (tf.keras.applications.InceptionV3, tf.keras.applications.inception_v3.preprocess_input),
}
PREPS, BASES, GAPMODELS = {}, {}, {}

def build_backbone(name):
    ctor, prep = BACKBONES[name]
    base = ctor(weights="imagenet", include_top=False, input_shape=(IMG, IMG, 3))
    base.trainable = False
    gap = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    PREPS[name], BASES[name], GAPMODELS[name] = prep, base, tf.keras.Model(base.input, gap)
    return GAPMODELS[name]

def extract(model, prep, imgs, batch=64):
    feats, t0 = [], time.time()
    for i in range(0, len(imgs), batch):
        b = np.repeat(imgs[i:i + batch][..., None], 3, axis=-1).astype("float32")
        feats.append(model.predict(prep(b), verbose=0))
        done = min(i + batch, len(imgs))
        if (i // batch) % 10 == 0:
            el = time.time() - t0
            eta = el / done * (len(imgs) - done)
            print(f"    {done}/{len(imgs)} | {el:.0f}s | sisa ~{eta:.0f}s", flush=True)
    return np.concatenate(feats)

DEEP = []
for name in BACKBONES:
    fpath, mpath = CACHE / f"deep_{name}.npy", CACHE / f"deep_{name}.json"
    F = None
    if fpath.exists() and mpath.exists():
        meta = json.loads(mpath.read_text())
        if meta.get("fingerprint") == FP and meta.get("rows") == len(X_img) and meta.get("img_size") == IMG:
            F = np.load(fpath)
            print(f"{name}: cache dipakai {F.shape}")
        else:
            print(f"{name}: cache usang (fingerprint/rows tidak cocok) -> dihitung ulang")
    if F is None:
        print(f"{name}: ekstraksi ...")
        model = build_backbone(name)
        F = extract(model, PREPS[name], X_img)
        np.save(fpath, F)
        mpath.write_text(json.dumps({"fingerprint": FP, "rows": int(F.shape[0]),
                                     "dims": int(F.shape[1]), "img_size": IMG, "backbone": name}))
        print(f"{name}: {F.shape}")
    assert F.shape[0] == len(X_img), f"{name}: {F.shape[0]} baris vs {len(X_img)} citra"
    assert not np.isnan(F).any(), f"{name}: ada NaN"
    DEEP.append(F.astype(np.float32))

Fdeep = np.concatenate(DEEP, axis=1)
print("deep gabungan:", Fdeep.shape)

# --- 6. Fitur handcrafted: LBP + Gabor -------------------------------------

def lbp_feat(img, P=8, R=1, grid=4):
    lbp = local_binary_pattern(img, P, R, method="uniform")
    h, w = lbp.shape
    gh, gw = h // grid, w // grid
    out = []
    for i in range(grid):
        for j in range(grid):
            patch = lbp[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            hist, _ = np.histogram(patch, bins=np.arange(0, P + 3), range=(0, P + 2), density=True)
            out.append(hist)
    return np.concatenate(out)

GABOR_KS = [gabor_kernel(frequency=fr, theta=t)
            for t in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4) for fr in (0.1, 0.25)]

def gabor_feat(img):
    """Magnitudo Gabor 4 orientasi x 2 frekuensi, mean + std -> 16 dimensi.

    Memakai cv2.filter2D dengan kernel dari skimage.filters.gabor_kernel: setara
    skimage.filters.gabor (selisih absolut ~1e-4) tetapi sekitar 10x lebih cepat di CPU.
    """
    g = img.astype("float32") / 255.0
    f = []
    for k in GABOR_KS:
        re = cv2.filter2D(g, cv2.CV_32F, np.real(k), borderType=cv2.BORDER_REFLECT)
        im = cv2.filter2D(g, cv2.CV_32F, np.imag(k), borderType=cv2.BORDER_REFLECT)
        m = np.sqrt(re ** 2 + im ** 2)
        f += [float(m.mean()), float(m.std())]
    return np.array(f)

hpath, hmeta = CACHE / "hand.npy", CACHE / "hand.json"
Fh = None
if hpath.exists() and hmeta.exists():
    meta = json.loads(hmeta.read_text())
    if meta.get("fingerprint") == FP and meta.get("rows") == len(X_img):
        Fh = np.load(hpath)
        print("handcrafted: cache dipakai", Fh.shape)
if Fh is None:
    t0 = time.time()
    Fh = np.stack([np.concatenate([lbp_feat(im), gabor_feat(im)]) for im in X_img]).astype(np.float32)
    np.save(hpath, Fh)
    hmeta.write_text(json.dumps({"fingerprint": FP, "rows": int(Fh.shape[0]), "dims": int(Fh.shape[1])}))
    print(f"handcrafted dihitung dalam {time.time() - t0:.1f} s")

assert Fh.shape[0] == len(X_img), f"handcrafted: {Fh.shape[0]} baris vs {len(X_img)} citra"
print("handcrafted:", Fh.shape, "| NaN:", bool(np.isnan(Fh).any()))

# --- 7. Latih dan evaluasi: 3 set fitur × 3 classifier ---------------------

FSETS = {
    "deep (3 backbone)": Fdeep,
    "handcrafted (LBP+Gabor)": Fh,
    "hybrid (deep+hand)": np.concatenate([Fdeep, Fh], axis=1),
}
for fname, F in FSETS.items():
    assert F.shape[0] == len(X_img), f"{fname}: {F.shape[0]} baris vs {len(X_img)} citra"

def metrics(y_true, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(akurasi=accuracy_score(y_true, pred),
                balanced_acc=balanced_accuracy_score(y_true, pred),
                sensitivitas=tp / (tp + fn) if (tp + fn) else np.nan,
                spesifisitas=tn / (tn + fp) if (tn + fp) else np.nan,
                f1_tb=f1_score(y_true, pred, zero_division=0),
                auc=roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan)

def models(n_trees=400):
    semua = {
        "LR":  make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        "RF":  RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, class_weight="balanced", random_state=SEED),
    }
    # TB_MODELS=LR membatasi classifier yang dilatih (untuk run cepat / uji luar saja).
    pilih = [m.strip().upper() for m in os.environ.get("TB_MODELS", "").split(",") if m.strip()]
    return {k: v for k, v in semua.items() if not pilih or k in pilih}

def score_of(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1], "proba"
    return m.decision_function(X), "margin"

N_TREES = 100 if QUICK else 400
results, fitted, skor = [], {}, {}
for fname, F in FSETS.items():
    for mname, m in models(N_TREES).items():
        m.fit(F[idx_tr], y_tr)
        s_va, kind = score_of(m, F[idx_va])
        s_te, _ = score_of(m, F[idx_te])
        thr0 = 0.5 if kind == "proba" else 0.0
        r = {"fitur": fname, "classifier": mname, "jenis_skor": kind, "threshold": thr0,
             **{f"val_{k}": v for k, v in metrics(y_va, s_va, thr0).items()},
             **{f"uji_{k}": v for k, v in metrics(y_te, s_te, thr0).items()}}
        results.append(r)
        fitted[(fname, mname)] = m
        skor[(fname, mname)] = (s_va, s_te, kind)
        print(f"{fname:24s} {mname:4s} thr={thr0:.1f} uji acc={r['uji_akurasi']:.3f} "
              f"sens={r['uji_sensitivitas']:.3f} spec={r['uji_spesifisitas']:.3f} auc={r['uji_auc']:.3f}")

res = pd.DataFrame(results)
res.to_csv(OUT / "hasil_kaggle.csv", index=False)

# --- 8. Metrik per sumber pada data uji ------------------------------------

best_key = max(skor, key=lambda k: metrics(y_te, skor[k][1], 0.5 if skor[k][2] == "proba" else 0.0)["auc"])
print("model terbaik menurut AUC uji:", best_key)

per_source = []
for (fname, mname), (s_va, s_te, kind) in skor.items():
    thr0 = 0.5 if kind == "proba" else 0.0
    for src_name in sorted(df_clean.source.unique()):
        mask = df_clean.source.values[idx_te] == src_name
        if mask.sum() == 0 or len(np.unique(y_te[mask])) < 2:
            continue
        mm = metrics(y_te[mask], s_te[mask], thr0)
        per_source.append({"fitur": fname, "classifier": mname, "sumber": src_name,
                           "n_uji": int(mask.sum()), **mm})
ps = pd.DataFrame(per_source)
ps.to_csv(OUT / "metrik_per_sumber.csv", index=False)
print(ps[ps.fitur == best_key[0]][["classifier", "sumber", "n_uji", "akurasi", "sensitivitas", "spesifisitas", "auc"]]
      .round(3).to_string(index=False))

# --- 9. Threshold operasional + CI bootstrap -------------------------------

def tune_threshold(y_true, score):
    grid = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 199)))
    best_t, best_j = float(grid[0]), -1.0
    for t in grid:
        m = metrics(y_true, score, t)
        j = m["sensitivitas"] + m["spesifisitas"] - 1
        if j > best_j:
            best_t, best_j = float(t), j
    at_edge = best_t in (float(grid[0]), float(grid[-1]))
    return best_t, best_j, at_edge, float(grid[0]), float(grid[-1])

def boot_ci(y_true, score, thr, n_boot=1000):
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) < 2:
            continue
        out.append(metrics(y_true[i], score[i], thr))
    return pd.DataFrame(out).quantile([0.025, 0.975]).round(3)

N_BOOT = 200 if QUICK else 1000
fname, mname = best_key
F = FSETS[fname]
m = fitted[best_key]
s_va, s_te, kind = skor[best_key]
thr0 = 0.5 if kind == "proba" else 0.0

print(f"=== UTAMA: {fname} + {mname}, threshold pra-registrasi {thr0} ===")
main_m = metrics(y_te, s_te, thr0)
for k, v in main_m.items():
    print(f"  uji {k:14s} {v:.3f}")
ci = boot_ci(y_te, s_te, thr0, N_BOOT)
print("\nCI 95% bootstrap:")
print(ci.to_string())

thr_v, j, at_edge, gmin, gmax = tune_threshold(y_va, s_va)
print(f"\n=== SENSITIVITAS: threshold Youden dari validasi = {thr_v:.4f} (J={j:.3f}) ===")
print(f"  rentang skor validasi {gmin:.4f} .. {gmax:.4f} | optimum di tepi grid: {at_edge}")
tuned_m = metrics(y_te, s_te, thr_v)
for k, v in tuned_m.items():
    print(f"  uji {k:14s} {v:.3f}")

pd.DataFrame([{"model": f"{fname} + {mname}", "threshold": thr0, **main_m},
              {"model": f"{fname} + {mname}", "threshold": thr_v, **tuned_m}]
             ).to_csv(OUT / "threshold.csv", index=False)
ci.to_csv(OUT / "bootstrap_ci.csv")

# --- 10. CAM untuk ResNet50 + LR -------------------------------------------

def outside_share(cam, margin=0.12):
    hh, ww = cam.shape
    inner = cam[int(hh * margin):int(hh * (1 - margin)), int(ww * margin):int(ww * (1 - margin))]
    return float(1 - inner.sum() / (cam.sum() + 1e-8))

def outside_lung_share(cam, support):
    """Fraksi CAM di luar mask paru, dengan bobot cakupan sel CAM."""
    lung = cv2.resize(support.astype(np.float32) / 255.0,
                      (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_AREA)
    total = float(cam.sum())
    if total <= 1e-8:
        return np.nan
    return float(1 - (cam * lung).sum() / total)

lr_res = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
lr_res.fit(DEEP[1][idx_tr], y_tr)
s_res_te = lr_res.predict_proba(DEEP[1][idx_te])[:, 1]
print("ResNet50 + LR (uji):", {k: round(v, 3) for k, v in metrics(y_te, s_res_te, 0.5).items()})

if "resnet50" not in BASES:          # fitur dari cache -> backbone belum dibangun
    build_backbone("resnet50")
base = BASES["resnet50"]
cam_model = tf.keras.Model(base.input, base.output)   # keluaran: peta fitur konvolusi

clf = lr_res.named_steps["logisticregression"]
scaler = lr_res.named_steps["standardscaler"]
coef_raw = clf.coef_[0] / scaler.scale_

def cams_for(imgs, batch=16):
    cams = []
    for i in range(0, len(imgs), batch):
        x = PREPS["resnet50"](
            np.repeat(imgs[i:i + batch][..., None], 3, axis=-1).astype("float32")
        )
        fm = cam_model.predict(x, verbose=0)
        batch_cams = np.tensordot(fm, coef_raw, axes=([3], [0]))
        batch_cams = np.maximum(batch_cams, 0)
        batch_cams /= batch_cams.max(axis=(1, 2), keepdims=True) + 1e-8
        cams.extend(batch_cams)
    return cams

pred = (s_res_te >= 0.5).astype(int)
test_cams = cams_for(X_img[idx_te])

# Contoh dipilih per jenis hasil supaya kasus TB pasti tampil: benar-TB, benar-normal,
# lalu yang salah (TB terlewat dan normal yang disebut TB) bila ada.
tp = np.where((pred == 1) & (y_te == 1))[0]
tn = np.where((pred == 0) & (y_te == 0))[0]
fp = np.where((pred == 1) & (y_te == 0))[0]
fn = np.where((pred == 0) & (y_te == 1))[0]
picks = list(tp[:2]) + list(tn[:2]) + list(fp[:1]) + list(fn[:1])
print(f"contoh CAM: {len(tp)} TB benar, {len(tn)} normal benar, {len(fp)} salah (normal->TB), "
      f"{len(fn)} salah (TB->normal) di seluruh data uji")
if len(picks) == 0:
    print("tidak ada citra uji untuk ditampilkan")

fig, axes = plt.subplots(max(len(picks), 1), 2, figsize=(6, 3 * max(len(picks), 1)), squeeze=False)
shares = []
for k, j in enumerate(picks):
    te_idx = idx_te[j]
    img = X_img[te_idx]
    cam = test_cams[j]
    shares.append((j, outside_share(cam), int(y_te[j]), int(pred[j])))
    axes[k, 0].imshow(img, cmap="gray")
    asli = "TB" if y_te[j] == 1 else "Normal"
    tebak = "TB" if pred[j] == 1 else "Normal"
    axes[k, 0].set_title(f"{asli} / tebak {tebak}", fontsize=9)
    axes[k, 1].imshow(img, cmap="gray")
    axes[k, 1].imshow(cv2.resize(cam, (IMG, IMG)), cmap="jet", alpha=0.45)
    axes[k, 0].axis("off"); axes[k, 1].axis("off")
plt.tight_layout()
plt.savefig(OUT / "cam_contoh.png", dpi=140)
plt.close(fig)

print("proporsi aktivasi di luar area tengah (makin tinggi makin tidak relevan secara klinis):")
for j, sh, yt, yp in shares:
    print(f"  citra uji ke-{j}: {sh:.2f} (label {'TB' if yt == 1 else 'Normal'} / tebak {'TB' if yp == 1 else 'Normal'})")

cam_rows = []
for j, te_idx in enumerate(idx_te):
    row = df_clean.iloc[te_idx]
    mask_label = "Normal" if int(row.label) == 0 else "TB"
    mask = segment_lung.load_mask(str(MASK_DIR), row.source, mask_label, row.path)
    outside_lung = np.nan
    if mask is not None:
        support = mask.astype(np.uint8) * 255
        if LUNG_SEGMENT:
            support = segment_lung.crop_square(support, mask)
        else:
            support = cv2.resize(support, (IMG, IMG), interpolation=cv2.INTER_AREA)
        outside_lung = outside_lung_share(test_cams[j], support)
    cam_rows.append({
        "idx_uji": int(j),
        "source": row.source,
        "path": row.path,
        "label": int(y_te[j]),
        "pred": int(pred[j]),
        "outside_share": outside_share(test_cams[j]),
        "outside_lung_share": outside_lung,
        "mask_available": mask is not None,
    })

cam_df = pd.DataFrame(cam_rows)
valid_lung_share = cam_df.outside_lung_share.dropna()
if valid_lung_share.empty:
    print("PERINGATAN: tidak ada CAM yang dapat dibandingkan dengan mask paru.")
else:
    print(f"CAM di luar mask paru: {len(valid_lung_share)}/{len(cam_df)} citra | "
          f"mean {valid_lung_share.mean():.3f} | median {valid_lung_share.median():.3f}")
cam_df.to_csv(OUT / "cam_outside_share.csv", index=False)

# --- 11. Uji luar: TBX11K --------------------------------------------------
#
# NLM sengaja TIDAK dipakai sebagai uji luar. Metadata QUB menunjukkan 700 citra
# TB-nya berasal dari NLM (394, paper Montgomery/Shenzhen) dan Belarus (306),
# sedangkan 406 dari 3.500 normalnya juga dari NLM — jadi seluruh 800 citra NLM
# sudah ada di dalam data latih. Menguji ke NLM berarti menguji ke data sendiri.
#
# TBX11K (mmcheng.net/tb) berasal dari rumah sakit lain di Tiongkok, dengan
# folder `tb` dan `health`, sehingga sah dipakai sebagai uji luar.

def index_external():
    rows = []
    # rglob, bukan iterdir: sejak 2026 Kaggle menaruh lampiran dataset di bawah
    # /kaggle/input/datasets/<owner>/<slug>/, sehingga isi tingkat pertama
    # /kaggle/input hanya ['datasets'].
    cands = {p.resolve() for p in IN.rglob("TBX11K") if p.is_dir()}
    if not cands:                                    # cadangan: nama folder lain
        cands = {p.resolve() for p in IN.rglob("*")
                 if p.is_dir() and "tbx11k" in p.name.lower()}
    if not cands:
        raise FileNotFoundError(
            "Dataset TBX11K tidak ditemukan. Isi /kaggle/input: "
            f"{sorted(p.name for p in IN.iterdir())}"
        )
    # Buang mount yang bersarang di dalam mount lain: rglob bisa mengembalikan
    # induk dan anaknya sekaligus (mis. `tbx11k/TBX11K`), dan menelusuri
    # keduanya membuat setiap berkas terhitung dua kali.
    mounts = sorted(p for p in cands if not any(q != p and q in p.parents for q in cands))
    seen = set()
    for d in mounts:
        for folder_name, label, kelas in [("tb", 1, "Tuberculosis"), ("health", 0, "Normal")]:
            for folder in sorted(p for p in d.rglob(folder_name) if p.is_dir()):
                # rglob: sebagian kemasan menyisipkan subfolder (mis. tb/imgs/).
                imgs = sorted(list(folder.rglob("*.png")) + list(folder.rglob("*.jpg")))
                if not imgs:
                    continue
                for p in imgs:
                    key = str(p.resolve())           # dedupe tahan beda kapitalisasi
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({"path": str(p), "label": label, "kelas": kelas,
                                 "source": "TBX11K"})
    return pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)

ext_df_raw = index_external()
hitung = ext_df_raw.label.value_counts().to_dict()
print("TBX11K:", {"TB": hitung.get(1, 0), "Normal": hitung.get(0, 0)}, "| total", len(ext_df_raw))
assert hitung.get(1, 0) == 800, f"TBX11K: TB {hitung.get(1, 0)} (harus 800)"
assert hitung.get(0, 0) == 3800, f"TBX11K: Normal {hitung.get(0, 0)} (harus 3800)"

ext_df_raw["size"] = ext_df_raw.path.map(lambda p: os.path.getsize(p))
FP_EXT = preprocessing_fingerprint(ext_df_raw, "tbx11k")
ext_mask_stats = {"applied": 0, "missing": 0, "rejected": 0}
X_ext = np.stack([
    load_prep(r.path, source=r.source, label=r.label,
              mask_stats=ext_mask_stats if LUNG_SEGMENT else None)
    for r in ext_df_raw.itertuples()
])
report_mask_stats("TBX11K", ext_mask_stats)
y_ext = ext_df_raw.label.values
print("citra uji luar:", X_ext.shape, "| positif TB:", int(y_ext.sum()))

Fext_deep = []
for name in BACKBONES:
    fpath, mpath = CACHE / f"deep_tbx_{name}.npy", CACHE / f"deep_tbx_{name}.json"
    F = None
    if fpath.exists() and mpath.exists():
        meta = json.loads(mpath.read_text())
        if meta.get("fingerprint") == FP_EXT and meta.get("rows") == len(X_ext):
            F = np.load(fpath)
            print(f"tbx11k {name}: cache dipakai {F.shape}")
    if F is None:
        print(f"tbx11k {name}: ekstraksi ...")
        model = build_backbone(name)
        F = extract(model, PREPS[name], X_ext)
        np.save(fpath, F)
        mpath.write_text(json.dumps({"fingerprint": FP_EXT, "rows": int(F.shape[0]),
                                     "dims": int(F.shape[1]), "img_size": IMG}))
    assert F.shape[0] == len(X_ext), f"tbx11k {name}: {F.shape[0]} vs {len(X_ext)}"
    Fext_deep.append(F.astype(np.float32))

Fext_deep = np.concatenate(Fext_deep, axis=1)
Fext_hand = np.stack([np.concatenate([lbp_feat(im), gabor_feat(im)]) for im in X_ext]).astype(np.float32)
print("fitur uji luar:", Fext_deep.shape, "+", Fext_hand.shape)

# --- Uji luar: model gabungan Kaggle -> TBX11K ------------------------------
#
# Model dilatih pada data latih gabungan Kaggle (tidak pernah melihat TBX11K),
# lalu diuji ke seluruh TBX11K. Metrik dihitung per set fitur.

ext = []
for fname2 in FSETS:
    if fname2 == "hybrid (deep+hand)":
        Ftr, Fte = FSETS[fname2], np.concatenate([Fext_deep, Fext_hand], axis=1)
    elif fname2 == "deep (3 backbone)":
        Ftr, Fte = FSETS[fname2], Fext_deep
    else:
        Ftr, Fte = FSETS[fname2], Fext_hand
    m3 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    m3.fit(Ftr[idx_tr], y_tr)
    s3 = m3.predict_proba(Fte)[:, 1]
    ext.append({"fitur": fname2, **metrics(y_ext, s3, 0.5)})
ext_df = pd.DataFrame(ext)
ext_df.to_csv(OUT / "uji_luar_tbx11k.csv", index=False)
print("uji luar TBX11K (latih pada gabungan Kaggle):")
print(ext_df.round(3).to_string(index=False))


# --- 12. Ringkasan untuk laporan -------------------------------------------

ringkas = res[["fitur", "classifier", "jenis_skor", "uji_akurasi", "uji_sensitivitas",
               "uji_spesifisitas", "uji_f1_tb", "uji_auc"]].copy()
ringkas.columns = ["Fitur", "Classifier", "Skor", "Akurasi", "Sensitivitas", "Spesifisitas", "F1 (TB)", "AUC"]
ringkas = ringkas.sort_values("AUC", ascending=False).round(3)
ringkas.to_csv(OUT / "tabel_hasil_laporan.csv", index=False)

print("## Jumlah citra")
print(pd.crosstab(df.source, df.kelas, margins=True).to_markdown())
print(f"\ndedup: SHA-256 {n_sha}, pHash {n_ph}, total {n_sha + n_ph} dari {len(df)} -> {len(df_clean)}")
print("\n## Dedup per kelas (dibuang dari kelas mana)")
print(per_kelas.to_markdown())
print(f"split: latih {len(idx_tr)} / validasi {len(idx_va)} / uji {len(idx_te)}")
print("\n## Metrik uji per kombinasi")
print(ringkas.to_markdown(index=False))
print(f"\n## Model terbaik: {fname} + {mname} (threshold {thr0})")
print(pd.DataFrame([main_m]).round(3).to_markdown(index=False))
print("\n## CI 95% bootstrap")
print(ci.to_markdown())
print("\n## Uji luar TBX11K (latih pada gabungan Kaggle)")
print(ext_df.round(3).to_markdown(index=False))

print("\nBerkas tersimpan di", OUT)
for p in sorted(OUT.iterdir()):
    print(" ", p.name, f"{p.stat().st_size / 1024:.1f} KB")
