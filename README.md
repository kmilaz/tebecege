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

Run penuh di Kaggle: https://www.kaggle.com/code/kamilazahwa/tbcege-run (GPU T4 ×2, run ±3,5 jam).
Log lengkap di [`out/pipeline_run.log`](out/pipeline_run.log), CSV di `out/`.

### Jumlah citra

| Sumber | Normal | TB | Total |
|---|---|---|---|
| QUB | 3.500 | 700 | 4.200 |
| PK | 514 | 2.494 | 3.008 |
| **Total** | **4.014** | **3.194** | **7.208** |

### Dedup

| Tahap | Hasil |
|---|---|
| SHA-256 | 29 citra dibuang |
| Kandidat pHash (Hamming ≤ 8) | 15.748 pasang |
| Ditolak konfirmasi piksel | 15.741 pasang |
| Duplikat terkonfirmasi | 7 citra dibuang |
| **Total dibuang** | **36 dari 7.208** |
| Duplikat berlabel berbeda | 0 |
| Duplikat lintas sumber | 0 |

Per kelas: **5 dibuang dari Normal**, **31 dibuang dari TB** (24 SHA + 7 pHash).
Sisa: 4.009 normal / 3.163 TB (rasio 1 : 0,789).

### Metrik uji (split 5.020 / 1.076 / 1.076)

| Fitur | Classifier | Akurasi | Sensitivitas | Spesifisitas | F1 (TB) | AUC |
|---|---|---|---|---|---|---|
| deep (3 backbone) | LR | 0,999 | 0,998 | 1,000 | 0,999 | 1,000 |
| hybrid (deep+hand) | LR | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| hybrid (deep+hand) | SVM | 0,998 | 0,996 | 1,000 | 0,998 | 1,000 |
| deep (3 backbone) | SVM | 0,997 | 0,994 | 1,000 | 0,997 | 1,000 |
| hybrid (deep+hand) | RF | 0,994 | 0,987 | 1,000 | 0,994 | 1,000 |
| handcrafted (LBP+Gabor) | SVM | 0,993 | 0,994 | 0,992 | 0,992 | 1,000 |
| handcrafted (LBP+Gabor) | LR | 0,993 | 0,989 | 0,995 | 0,992 | 0,999 |
| deep (3 backbone) | RF | 0,988 | 0,975 | 0,998 | 0,986 | 1,000 |
| handcrafted (LBP+Gabor) | RF | 0,986 | 0,975 | 0,995 | 0,984 | 0,999 |

Per sumber pada data uji: PK 0,998–1,000; QUB 0,984–1,000.
Threshold pra-registrasi 0,5 memberi 0,999; threshold Youden dari validasi (0,2985) juga 0,999.
CI 95% bootstrap akurasi: 0,997–1,000.

### NLM

| Eksperimen | Akurasi | Sensitivitas | Spesifisitas | AUC |
|---|---|---|---|---|
| 10-fold CV (hybrid + LR) | 0,838 ± 0,039 | 0,817 ± 0,062 | 0,857 ± 0,029 | 0,913 ± 0,044 |
| Uji luar: deep → NLM | 0,510 | 0,025 | 0,980 | 0,604 |
| Uji luar: handcrafted → NLM | 0,482 | 0,107 | 0,847 | 0,402 |
| Uji luar: hybrid → NLM | 0,514 | 0,025 | 0,988 | 0,552 |

### Temuan utama

Angka uji Kaggle ≈ 1,000, tetapi model yang dilatih pada gabungan Kaggle lalu diuji ke NLM
menyebut hampir semua citra sebagai normal (sensitivitas 0,025–0,107). Artinya pemisahan di dataset
Kaggle sebagian besar ditentukan ciri akuisisi tiap sumber, bukan gambaran TB. CAM mendukung ini:
aktivasi menumpuk di luar lapang paru (`outside_share` 0,00 / 0,04 / 0,22 pada tiga contoh, lihat
`out/cam_contoh.png`).

Angka yang bisa dipertanggungjawabkan untuk klaim "bisa dipakai di rumah sakit lain" adalah NLM
10-fold CV (0,838 ± 0,039), bukan angka Kaggle.

