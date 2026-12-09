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

Uji luar: `surekhatammisetti/tbx11k` — TBX11K (`mmcheng.net/tb`), 800 TB dan 3.800 normal dari rumah
sakit di Tiongkok.

**Montgomery/Shenzhen (NLM) sengaja tidak dipakai sebagai uji luar.** Metadata QUB
(`Tuberculosis.metadata.xlsx`) menunjukkan 394 dari 700 citra TB-nya berasal dari paper Montgomery/Shenzhen
dan 406 dari 3.500 normalnya juga, sehingga seluruh 800 citra NLM sudah ada di dalam data latih. Dulu
tahap ini dipakai dan hasilnya menyesatkan: menguji ke data yang sudah dilihat model.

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
10. **Uji luar TBX11K**: model dilatih pada gabungan Kaggle lalu diuji ke TBX11K (sumber berbeda).

## Berkas

```
src/tb_pipeline.py        seluruh pipeline (satu sumber kebenaran), bisa dijalankan langsung
notebooks/kaggle_run.py   sumber notebook runner (format persen `# %%`)
notebooks/kaggle_run.ipynb  notebook yang dijalankan di Kaggle: clone repo → jalankan pipeline
notebooks/to_ipynb.py     konverter .py → .ipynb
out/                      hasil: CSV metrik, tabel, gambar CAM
```

## Cache fitur antar-run

Kaggle memulai container baru tiap run, jadi fitur deep diekstrak ulang setiap kali. `src/kaggle_cache.py`
menutup biaya itu: cache disimpan sebagai Kaggle Dataset privat sekali, lalu dipulihkan di run berikutnya.

```bash
python src/kaggle_cache.py restore     # pulihkan cache bila datasetnya dilampirkan
python src/get_data.py                 # siapkan dataset
python src/tb_pipeline.py              # jalankan pipeline
python src/kaggle_cache.py publish     # unggah cache (dilewati bila tidak ada yang baru)
```

Pipeline tetap memeriksa fingerprint cache, jadi cache milik data lain tidak akan dipakai walau
terpulihkan. Nama dataset bisa diubah lewat `TB_CACHE_SLUG` (bawaan `tebecege-cache`).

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

### Uji luar TBX11K (3.800 normal, 800 TB)

Model dilatih pada data latih gabungan Kaggle (tidak pernah melihat TBX11K), lalu diuji ke seluruh TBX11K.

| Fitur | Akurasi | Balanced acc | Sensitivitas | Spesifisitas | AUC |
|---|---|---|---|---|---|
| deep (3 backbone) | 0,832 | 0,523 | 0,050 | 0,996 | 0,609 |
| handcrafted (LBP+Gabor) | 0,820 | 0,507 | 0,029 | 0,986 | 0,438 |
| hybrid (deep+hand) | 0,830 | 0,515 | 0,031 | 0,998 | 0,564 |

Akurasi 0,83 terlihat tinggi hanya karena 82,6% citra TBX11K adalah normal. Sensitivitas 3-5% dan
balanced accuracy ~0,51 menunjukkan model praktis menyebut semua citra "normal"; AUC 0,44-0,61
setara tebakan.

### PPV dan NPV pada prevalensi nyata

Akurasi mentah tidak dipakai sebagai ringkasan karena prevalensi skrining TB rendah. PPV/NPV dihitung dari
sensitivitas dan spesifisitas tiap sumber uji pada prevalensi 1% dan 5%.

| Model (sumber uji) | Sens | Spec | PPV @1% | PPV @5% | NPV @1% |
|---|---|---|---|---|---|
| Kaggle gabungan (deep+LR) | 0,998 | 0,9996 | 96,2% | 99,2% | 100,0% |
| TBX11K (deep+LR) | 0,050 | 0,996 | 11,2% | 39,7% | 99,0% |
| PadChest (100 contoh seimbang) | 0,200 | 0,920 | 2,5% | 11,6% | 99,1% |

Baris Kaggle terlihat sempurna justru karena spesifisitasnya 0,9996 — angka yang hanya mungkin bila model
mengenali dataset, bukan penyakit. Di sumber lain, dari 100 alarm TB hanya sekitar 2 yang benar.

### Uji sumber (`src/uji_sumber.py`)

_Diisi setelah run uji sumber._

### Fine-tune ResNet50 (`src/finetune.py`)

Percobaan perbaikan: 30 layer terakhir dibuka, augmentasi (rotasi, zoom, kontras, brightness, JPEG acak),
bobot seimbang per sel sumber x kelas, 30 epoch, LR 5e-5, early stopping pada AUC validasi.

| Skema | Akurasi | Balanced acc | Sens | Spec | AUC |
|---|---|---|---|---|---|
| Uji Kaggle gabungan | 0,625 | 0,579 | 0,189 | 0,968 | 0,774 |
| TBX11K @0,5 | 0,842 | 0,546 | 0,093 | 0,999 | 0,609 |
| TBX11K @ambang kalibrasi | 0,833 | 0,608 | 0,263 | 0,954 | 0,609 |

Hasilnya **tidak memperbaiki** baseline: AUC dalam domain turun dari 0,999 ke 0,774, dan AUC lintas sumber
tetap 0,609. Log per epoch menunjukkan AUC data latih bertahan ~0,50 sementara AUC validasi 0,77 — tanda
augmentasi terlalu keras sehingga data latih dan validasi berperilaku seperti dua distribusi berbeda.
Kesimpulan: konfigurasi ini belum menyelesaikan masalah, dan langkah berikutnya adalah augmentasi yang jauh
lebih ringan, atau MIL berbasis patch dengan kotak lesi TBX11K.

### Temuan utama

Angka uji Kaggle mendekati 1,000. CAM menunjukkan aktivasi model menumpuk di luar lapang paru
(`outside_share` 0,00 / 0,04 / 0,22 pada tiga contoh, lihat `out/cam_contoh.png`), jadi sebagian
pemisahan berasal dari ciri akuisisi tiap sumber, bukan gambaran TB.

Hasil uji luar TBX11K menegaskan hal yang sama lebih keras: balanced accuracy ~0,51 dan sensitivitas
3-5% pada 800 kasus TB. Jadi angka ~1,000 di Kaggle tidak dapat dipakai sebagai klaim performa klinis;
yang dilaporkan sebagai hasil jujur adalah uji luar TBX11K ini.

