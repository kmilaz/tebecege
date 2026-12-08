#@title 100 contoh prediksi pada data uji luar PadChest (Spanyol)
# Sel tipis: logikanya di src/uji_padchest.py (repo). Jalankan setelah sel
# pipeline, di sesi yang sama.
#
# Syarat: lampirkan dataset Kaggle "padchest224-complete"
# (wassimfouratelamri/padchest224-complete, 12,7 GB). Tanpa dataset ini sel
# akan berhenti dengan FileNotFoundError yang menyebutkan isi /kaggle/input.

import sys
from pathlib import Path

DEST = "/kaggle/working/tebecege"
if DEST not in sys.path:
    sys.path.insert(0, DEST + "/src")

from infer import Detektor            # noqa: E402
from uji_padchest import jalankan     # noqa: E402

try:
    det
except NameError:
    det = Detektor()

hasil = jalankan(
    det,
    n=100,             # jumlah citra ditampilkan
    n_tb=50,           # sisanya normal (mode seimbang)
    mode="seimbang",   # seimbang | acak | salah
    n_kol=10,
    seed=42,
    cam=True,          # heatmap ResNet50 ditumpuk di tiap kotak; False = citra saja
)

print(f"\ngambar: {hasil['gambar']}")
