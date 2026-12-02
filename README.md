# tebecege — skrining TB paru dari rontgen dada

Klasifikasi biner **normal vs tuberkulosis** pada citra rontgen dada (CXR), memakai gabungan dua dataset
Kaggle publik. Pipeline berjalan di Kaggle Notebook (GPU), bukan di laptop; kode di repo ini diambil oleh
notebook lewat `git clone`.

## Dataset

| Sumber | Normal | TB | Format |
|---|---|---|---|
| `tawsifurrahman/tuberculosis-tb-chest-xray-dataset` (QUB, Qatar University) | 3.500 | 700 | PNG 512×512 |
| `yasserhessein/tuberculosis-chest-x-rays-images` (PK, Mendeley `10.17632/8j2g3csprk.2`) | 514 | 2.494 | JPG 256×256 |
| **Gabungan** | **4.014** | **3.194** | rasio 1,26 : 1 |

Uji luar: `raddar/tuberculosis-chest-xrays-shenzhen` (662) dan `raddar/tuberculosis-chest-xrays-montgomery`
(138) — mirror Kaggle dari dataset NLM. Mirror dipakai karena URL NLM langsung menolak permintaan
(HTTP 403 dari mesin pengembang), dan versi Colab dulu gagal senyap.

## Alur (`src/tb_pipeline.py`)

1. **Indeks** kedua dataset + statistik resolusi per sumber.
2. **Dedup tiga tahap**: SHA-256 → kandidat pHash 64-bit (Hamming ≤ 8) → **konfirmasi piksel**
   (korelasi 128×128 ≥ 0,985 dan MAD ≤ 3). Tahap konfirmasi wajib: pada data ini pasangan di Hamming 6
   punya median korelasi piksel 0,82, jadi pHash saja membuang ribuan citra berbeda. Dilaporkan per kelas
   (berapa dibuang dari TB dan dari Normal), termasuk duplikat berlabel berbeda dan lintas sumber.
3. **Praproses**: grayscale 8-bit → resize 224 → CLAHE, di-cache bersama manifest fingerprint.
4. **Split** stratified 70/15/15 dengan strata `label|source`, disimpan ke `.npz` **dan dibaca kembali**.
5. **Fitur deep**: MobileNetV2 + ResNet50 + InceptionV3 (ImageNet, beku, global average pooling) → 5.376 dim.
6. **Fitur handcrafted**: LBP (P=8, R=1, grid 4×4 → 160) + Gabor (4 orientasi × 2 frekuensi → 16).
7. **Model**: LR, SVM RBF, RF untuk tiap set fitur; threshold pra-registrasi 0,5 (probabilitas) dan
   **0** (margin SVM).
8. **Analisis**: metrik per sumber, threshold Youden dari validasi saja, CI 95% bootstrap.
9. **CAM** ResNet50 + LR dan ukuran `outside_share`.
10. **Uji luar NLM**: 10-fold CV dan evaluasi model gabungan pada NLM.

## Berkas

```
src/tb_pipeline.py        seluruh pipeline (satu sumber kebenaran), bisa dijalankan langsung
notebooks/kaggle_run.py   sumber notebook runner (format persen `# %%`)
notebooks/kaggle_run.ipynb  notebook yang dijalankan di Kaggle: clone repo → jalankan pipeline
notebooks/to_ipynb.py     konverter .py → .ipynb
out/                      hasil: CSV metrik, tabel, gambar CAM
```

## Menjalankan

Di Kaggle: buka `notebooks/kaggle_run.ipynb`, lampirkan empat dataset di atas, aktifkan GPU dan Internet,
lalu *Save Version → Save & Run All*.

Di laptop (butuh TensorFlow):

```bash
TB_INPUT=/path/ke/input TB_WORK=/path/ke/kerja python src/tb_pipeline.py
```

Variabel lingkungan: `TB_INPUT` (bawaan `/kaggle/input`), `TB_WORK` (bawaan `/kaggle/working`),
`TB_QUICK=1` untuk subset cepat.

Regenerasi notebook dari sumber:

```bash
python notebooks/to_ipynb.py notebooks/kaggle_run.py
```

## Hasil

Lihat `out/` dan bagian hasil di bawah setelah run penuh.
