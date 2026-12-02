# %% [markdown]
# # TBCege — menjalankan pipeline dari repo
#
# Notebook ini hanya *runner*: ia mengambil kode dari GitHub lalu menjalankannya.
# Seluruh logika ada di [`src/tb_pipeline.py`](https://github.com/kmilaz/tebecege/blob/main/src/tb_pipeline.py)
# supaya bisa diuji dan di-review sebagai kode biasa, bukan tersembunyi di dalam sel notebook.
#
# **Dataset yang harus dilampirkan** (Add Data):
# - `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`
# - `yasserhessein/tuberculosis-chest-x-rays-images`
# - `raddar/tuberculosis-chest-xrays-shenzhen`
# - `raddar/tuberculosis-chest-xrays-montgomery`
#
# **Pengaturan:** Accelerator GPU T4 x2 atau P100, Internet **On** (untuk `git clone` dan bobot ImageNet).
#
# Hasil ditulis ke `/kaggle/working/out/`. Notebook ini bisa di-*Save Version → Save & Run All*.

# %%
import os
import subprocess
import sys

REPO = "https://github.com/kmilaz/tebecege.git"
DEST = "/kaggle/working/tebecege"

print(subprocess.run(["git", "clone", "--depth", "1", REPO, DEST],
                     capture_output=True, text=True).stderr or "clone ok")

# %%
import os
import pathlib
import subprocess
import sys

print("isi /kaggle/input:", sorted(p.name for p in pathlib.Path("/kaggle/input").iterdir()))

env = dict(os.environ)
env["TB_INPUT"] = "/kaggle/input"
env["TB_WORK"] = "/kaggle/working"
env.setdefault("TB_QUICK", "0")          # "1" untuk uji alur cepat

log_path = "/kaggle/working/pipeline.log"
with open(log_path, "w", encoding="utf-8") as fh:
    proc = subprocess.run([sys.executable, "src/tb_pipeline.py"], cwd=DEST, env=env,
                          stdout=fh, stderr=subprocess.STDOUT)

print(open(log_path, encoding="utf-8").read()[-30000:])
if proc.returncode != 0:
    raise RuntimeError(f"pipeline gagal dengan kode {proc.returncode}; lihat {log_path}")

# %%
# Tampilkan hasil supaya terbaca di halaman notebook.
import glob

for path in sorted(glob.glob("/kaggle/working/out/*")):
    print("=" * 78)
    print(path)
    if path.endswith((".csv", ".md")):
        print(open(path, encoding="utf-8").read())
