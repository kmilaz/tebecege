"""Segmentasi paru (PSPNet torchxrayvision) + crop untuk pipeline tebecege.

Pemakaian (di Kaggle, dengan dataset asli terlampir):
    pip install -q torchxrayvision        # sebaiknya pin versinya, mis. torchxrayvision==1.x
    python src/segment_lung.py masks      # buat mask -> $TB_WORK/masks
    python src/segment_lung.py stats      # QC angka -> $TB_WORK/mask_stats.csv
    python src/segment_lung.py montage    # QC visual -> $TB_WORK/qc_*.png

Dipakai dari pipeline:
    from segment_lung import load_mask, crop_square
    img = np.array(Image.open(path).convert("L").resize((512, 512)))
    m = load_mask(mask_root, source, label, path)
    out = crop_square(img, m) if m is not None else img   # fallback: citra penuh

Semua koordinat memakai ruang 512x512 (SIZE) yang sama dengan input segmentasi.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

INPUT = os.environ.get("TB_INPUT", "/kaggle/input")
WORK = os.environ.get("TB_WORK", "/kaggle/working")
MASK_DIR = os.environ.get("TB_MASKS", f"{WORK}/masks")

SIZE = 512          # ukuran input segmentasi dan ukuran hasil crop
THR = 0.5           # threshold probabilitas PSPNet
MARGIN = 0.05       # margin crop (fraksi sisi terpanjang)
MIN_AREA = 0.12     # mask dengan luas < 12% citra ditandai gagal
BATCH = 16


# ---------- indeks citra ----------
def select(root):
    """Petakan folder ke (source, label); None bila folder tidak dipakai."""
    r = root.replace("\\", "/")
    table = [
        ("Normal Chest X-rays", ("PK", "Normal")),
        ("TB Chest X-rays", ("PK", "TB")),
        ("TB_Chest_Radiography_Database/Normal", ("QUB", "Normal")),
        ("TB_Chest_Radiography_Database/Tuberculosis", ("QUB", "TB")),
        ("TBX11K/imgs/health", ("TBX11K", "Normal")),
        ("TBX11K/imgs/tb", ("TBX11K", "TB")),
    ]
    for suffix, val in table:
        if r.endswith(suffix):
            return val
    return None


def list_items(input_dir=INPUT):
    """Daftar (source, label, path) terurut; harus 11.808 untuk data lengkap."""
    items = []
    for root, _, fs in os.walk(input_dir):
        s = select(root)
        if s:
            imgs = [os.path.join(root, f) for f in fs
                    if f.lower().endswith((".png", ".jpg", ".jpeg"))]
            items += [(s[0], s[1], f) for f in sorted(imgs)]
    return items


def mask_path(src, lab, f, mask_dir=MASK_DIR):
    # nama folder induk disertakan agar nama file yang sama tidak saling menimpa
    return f"{mask_dir}/{src}/{lab}/{os.path.splitext(os.path.basename(f))[0]}.png"


# ---------- pembuatan mask ----------
def clean_mask(m):
    m = ndi.binary_closing(m, iterations=5)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 2:  # simpan dua komponen terbesar (paru kiri + kanan)
        sizes = ndi.sum(m, lab, range(1, n + 1))
        keep = np.argsort(sizes)[-2:] + 1
        m = np.isin(lab, keep)
    return m.astype(np.uint8)


def qc(m):
    """Return (fraksi luas, jumlah komponen)."""
    _, n = ndi.label(m)
    return float(m.mean()), int(n)


def build_masks(items, limit=None, max_min=None):
    import torch
    import torchxrayvision as xrv

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seg = xrv.baseline_models.chestx_det.PSPNet().to(dev).eval()
    lung = [seg.targets.index("Left Lung"), seg.targets.index("Right Lung")]
    ex = ThreadPoolExecutor(4)

    def load(p):
        return np.array(Image.open(p).convert("L").resize((SIZE, SIZE)))

    def masks_batch(paths):
        imgs = list(ex.map(load, paths))
        x = np.stack([xrv.datasets.normalize(a, 255) for a in imgs])
        x = torch.from_numpy(x)[:, None].float().to(dev)
        with torch.no_grad():
            out = torch.sigmoid(seg(x))
        return (out[:, lung].max(1).values > THR).cpu().numpy().astype(np.uint8)

    work = items[:limit] if limit else items
    todo = [(s, l, f, mask_path(s, l, f)) for s, l, f in work]
    todo = [t for t in todo if not os.path.exists(t[3])]  # bisa dilanjutkan
    print(f"sudah ada: {len(work) - len(todo)} | diproses: {len(todo)}")

    t0 = time.time()
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        ms = masks_batch([c[2] for c in chunk])
        for (_, _, _, mp), m in zip(chunk, ms):
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            Image.fromarray(clean_mask(m) * 255).save(mp)
        if (i // BATCH) % 25 == 0:
            print(f"{i + len(chunk)}/{len(todo)}  {(time.time() - t0) / 60:.1f} mnt", flush=True)
        if max_min and (time.time() - t0) / 60 > max_min:
            print("berhenti sesuai max_min; jalankan lagi untuk melanjutkan")
            break
    print(f"selesai, {(time.time() - t0) / 60:.1f} menit")


# ---------- QC ----------
def mask_stats(items, out_csv=f"{WORK}/mask_stats.csv"):
    import pandas as pd

    rows = []
    for s, l, f in items:
        mp = mask_path(s, l, f)
        if os.path.exists(mp):
            m = (np.array(Image.open(mp)) > 127).astype(np.uint8)
            a, n = qc(m)
            rows.append(dict(source=s, label=l, src_path=f, mask_path=mp, area=a, n=n))
    df = pd.DataFrame(rows)
    df["flag"] = (df.area < MIN_AREA) | (df.n != 2)
    df.to_csv(out_csv, index=False)
    print("mask:", len(df), "dari", len(items), "citra | ditandai:", int(df.flag.sum()))
    print(df.groupby(["source", "label"]).flag.agg(["mean", "sum", "count"]))
    print(df.groupby(["source", "label"]).area.describe()[["min", "25%", "50%", "75%", "max"]])
    return df


def montage(df, n=16, path="qc.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.sample(min(n, len(df)), random_state=0)
    fig, axs = plt.subplots(4, 8, figsize=(24, 12))
    for ax in axs.ravel():
        ax.axis("off")
    for k, r in enumerate(d.itertuples()):
        img = np.array(Image.open(r.src_path).convert("L").resize((SIZE, SIZE)))
        m = np.array(Image.open(r.mask_path)) > 127
        a, b = axs.ravel()[2 * k], axs.ravel()[2 * k + 1]
        a.imshow(img, cmap="gray")
        a.set_title(f"{r.source}/{r.label}", fontsize=8)
        b.imshow(img, cmap="gray")
        b.imshow(np.ma.masked_where(~m, m), alpha=0.4, cmap="autumn")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


# ---------- crop (dipakai pipeline) ----------
def load_mask(mask_dir, src, lab, f):
    """Baca mask biner (bool, SIZExSIZE); None bila tidak ada atau gagal QC."""
    mp = mask_path(src, lab, f, mask_dir)
    if not os.path.exists(mp):
        return None
    m = np.array(Image.open(mp)) > 127
    a, n = qc(m.astype(np.uint8))
    if a < MIN_AREA or n != 2:
        return None
    return m


def crop_square(img, m, margin=MARGIN, mode="crop"):
    """Crop bounding box paru + margin, pad ke persegi, resize ke SIZE.

    mode="crop": area di luar paru tetap ada (aman dari kebocoran bentuk mask).
    mode="mask": piksel di luar paru dihitamkan sebelum crop.
    """
    import cv2

    ys, xs = np.where(m)
    if len(ys) == 0:
        return img
    h, w = m.shape
    pad = int(margin * max(h, w))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    src = img * m if mode == "mask" else img
    c = src[y0:y1, x0:x1]
    s = max(c.shape)
    sq = np.zeros((s, s), np.uint8)
    oy, ox = (s - c.shape[0]) // 2, (s - c.shape[1]) // 2
    sq[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


# ---------- CLI ----------
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "masks"
    items = list_items()
    print("citra terpilih:", len(items))
    if cmd == "masks":
        build_masks(items)
    elif cmd == "stats":
        mask_stats(items)
    elif cmd == "montage":
        df = mask_stats(items)
        montage(df[df.flag], path=f"{WORK}/qc_flag.png")
        for s in df.source.unique():
            montage(df[~df.flag & (df.source == s)], path=f"{WORK}/qc_{s}.png")
    else:
        sys.exit("perintah: masks | stats | montage")