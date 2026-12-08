# %% [markdown]
# # TBCege — menjalankan pipeline dari repo
#
# Notebook ini hanya *runner*: ia mengambil kode dari GitHub lalu menjalankannya.
# Seluruh logika ada di [`src/tb_pipeline.py`](https://github.com/kmilaz/tebecege/blob/main/src/tb_pipeline.py)
# supaya bisa diuji dan di-review sebagai kode biasa, bukan tersembunyi di dalam sel notebook.
#
# **Pengaturan:** Accelerator GPU T4, Internet **On** (untuk `git clone`, bobot ImageNet, dan
# unduhan dataset cadangan).
#
# Dataset diambil oleh `src/get_data.py`: kalau keempat dataset dilampirkan lewat *Add Data*, dipakai
# langsung; kalau tidak, diunduh lewat Kaggle API ke `/kaggle/working/data`. Lampiran yang diharapkan:
# `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`, `yasserhessein/tuberculosis-chest-x-rays-images`,
# `raddar/tuberculosis-chest-xrays-shenzhen`, `raddar/tuberculosis-chest-xrays-montgomery`.
#
# Hasil ditulis ke `/kaggle/working/out[_quick][_seg]/`. Bisa dijalankan dengan *Save Version → Save & Run All*.

# %%
import pathlib
import subprocess

DEST = "/kaggle/working/tebecege"
if not pathlib.Path(DEST).exists():
    clone = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/kmilaz/tebecege.git", DEST],
        capture_output=True, text=True,
    )
    print(clone.stderr or "clone ok")
else:
    print("repo sudah ada di", DEST)

# %%
import os
import pathlib
import sys

print("isi /kaggle/input:", sorted(p.name for p in pathlib.Path("/kaggle/input").iterdir()))

env = dict(os.environ)
env["TB_INPUT"] = "/kaggle/input"
env["TB_WORK"] = "/kaggle/working"
env.setdefault("TB_QUICK", "0")          # "1" untuk uji alur cepat
env.setdefault("TB_LUNG_SEGMENT", "0")

fetch = subprocess.run([sys.executable, "src/get_data.py"], cwd=DEST, env=env,
                       capture_output=True, text=True)
print(fetch.stdout[-4000:])
if fetch.returncode != 0:
    print(fetch.stderr[-4000:])
    raise RuntimeError("get_data gagal")
env["TB_INPUT"] = fetch.stdout.strip().splitlines()[-1]
print("akar dataset:", env["TB_INPUT"])

variant_suffix = ("_quick" if env["TB_QUICK"] == "1" else "") + (
    "_seg" if env["TB_LUNG_SEGMENT"] == "1" else "")
out_dir = pathlib.Path(env["TB_WORK"]) / f"out{variant_suffix}"
log_path = str(pathlib.Path(env["TB_WORK"]) / f"pipeline{variant_suffix}.log")
with open(log_path, "w", encoding="utf-8") as fh:
    proc = subprocess.run([sys.executable, "src/tb_pipeline.py"], cwd=DEST, env=env,
                          stdout=fh, stderr=subprocess.STDOUT)

print(open(log_path, encoding="utf-8").read()[-30000:])
if proc.returncode != 0:
    raise RuntimeError(f"pipeline gagal dengan kode {proc.returncode}; lihat {log_path}")

# %%
# Tampilkan hasil supaya terbaca di halaman notebook.
import glob

for path in sorted(glob.glob(str(out_dir / "*"))):
    print("=" * 78)
    print(path)
    if path.endswith((".csv", ".md")):
        print(open(path, encoding="utf-8").read())
