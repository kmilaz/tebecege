---
title: "Klasifikasi Tuberkulosis pada Citra Rontgen Dada"
subtitle: "Hasil eksperimen dan perbandingan tanpa dan dengan segmentasi paru"
date: "9 Desember 2026"
lang: id
---

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Abstrak

Penelitian ini mengevaluasi pipeline klasifikasi biner normal versus tuberkulosis (TB) pada citra rontgen dada yang menggabungkan dataset QUB dan PK, dengan TBX11K sebagai uji luar. Pipeline memakai tiga backbone CNN beku (MobileNetV2, ResNet50, InceptionV3), fitur LBP dan Gabor, serta classifier logistic regression (LR), support vector machine (SVM), dan random forest (RF). Evaluasi mencakup metrik internal, uji lintas sumber, uji luar, analisis class activation map (CAM), dan perbandingan praproses dengan dan tanpa mask paru. Pada data uji internal, model utama mencapai akurasi 0,999 dan sensitivitas 0,998. Pada TBX11K, sensitivitas turun menjadi 0,050 dengan AUC 0,609, walaupun akurasi tetap 0,832 karena 82,6% citra TBX11K adalah normal. Segmentasi paru menaikkan sensitivitas luar menjadi 0,154 dan AUC 0,703, dengan penurunan akurasi internal menjadi 0,997. Uji lintas sumber QUB ke PK jatuh ke akurasi 0,536. Analisis CAM menunjukkan rata-rata 38,7% aktivasi model berada di luar mask paru. Hasil ini menunjukkan bahwa akurasi internal yang tinggi mencerminkan pengenalan sumber citra, sedangkan akurasi luar yang tampak tinggi menutupi sensitivitas yang rendah.

Kata kunci: tuberkulosis, rontgen dada, segmentasi paru, generalisasi, kebocoran sumber

# 1. Pendahuluan

Tuberkulosis (TB) masih menjadi masalah kesehatan global, dan rontgen dada dipakai luas sebagai salah satu alat skrining. Model pembelajaran mesin banyak dilaporkan mencapai akurasi tinggi pada tugas ini. Sebagian besar laporan tersebut dievaluasi pada data dari distribusi yang sama dengan data latih, sehingga angka tinggi belum tentu bertahan di rumah sakit lain.

Pipeline pada penelitian ini dibangun dari dua dataset publik, QUB dan PK, lalu diuji ke TBX11K sebagai sumber ketiga. Kedua dataset latih memiliki keterkaitan kuat antara sumber dan label: QUB didominasi citra normal, sedangkan PK didominasi citra TB. Kondisi ini membuka jalan bagi model untuk memakai ciri akuisisi sebagai pengganti ciri penyakit.

Laporan ini menjawab tiga pertanyaan. Pertama, seberapa baik pipeline bekerja pada data internal, lintas sumber, dan uji luar. Kedua, apakah segmentasi paru memperbaiki kemampuan generalisasi. Ketiga, mengapa akurasi internal sangat tinggi, mengapa akurasi uji luar bisa rendah, dan mengapa akurasi uji luar yang tampak tinggi tetap menyesatkan.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2. Data dan Metode

## 2.1 Dataset

Data latih menggabungkan dua sumber Kaggle: QUB (Qatar University) dan PK (Mendeley). Uji luar memakai TBX11K dari rumah sakit di Tiongkok. PadChest dipakai hanya untuk demonstrasi 100 citra, bukan uji formal.

: Tabel 1. Komposisi dataset yang dipakai.

| Dataset | Normal | TB | Total | Peran |
| --- | ---: | ---: | ---: | --- |
| QUB | 3.500 | 700 | 4.200 | latih dan uji |
| PK | 514 | 2.494 | 3.008 | latih dan uji |
| Gabungan | 4.014 | 3.194 | 7.208 | latih dan uji |
| TBX11K | 3.800 | 800 | 4.600 | uji luar |
| PadChest | 34.879 | 164 | 35.043 | demo 100 citra |

Rasio kelas pada data gabungan adalah 1,26 normal untuk setiap 1 citra TB. Rasio ini hampir setara, tetapi sebarannya berbeda tajam antar sumber: QUB berisi 83,3% normal, sedangkan PK berisi 82,9% TB.

## 2.2 Deduplikasi dan pembagian data

Deduplikasi berjalan dalam tiga tahap. Tahap pertama membuang citra dengan hash SHA-256 identik. Tahap kedua mencari kandidat duplikat dengan pHash 64-bit pada jarak Hamming maksimal 8. Tahap ketiga mengonfirmasi setiap kandidat dengan korelasi piksel 128×128 minimal 0,985 dan mean absolute difference maksimal 3. Konfirmasi ini penting karena pada data ini pasangan dengan Hamming 6 pun masih memiliki median korelasi piksel 0,82.

Data yang tersisa dibagi 70/15/15 secara stratified dengan strata `label|source`, lalu disimpan dan dibaca kembali untuk memastikan konsistensi. Data uji berisi 1.076 citra, terdiri dari 475 TB dan 601 normal.

## 2.3 Fitur dan model

Fitur deep diambil dari tiga backbone ImageNet yang beku, yaitu MobileNetV2, ResNet50, dan InceptionV3, dengan global average pooling. Totalnya 5.376 dimensi. Fitur handcrafted terdiri dari LBP (P=8, R=1, grid 4×4, 160 dimensi) dan Gabor (4 orientasi × 2 frekuensi, 16 dimensi). Tiga set fitur diuji: deep, handcrafted, dan hybrid.

Setiap set fitur dilatih dengan LR, SVM RBF, dan RF. Ambang pra-registrasi adalah 0,5 untuk skor probabilitas dan 0 untuk margin SVM. Ambang Youden juga dihitung, tetapi hanya dari data validasi. Interval kepercayaan 95% dihitung dengan bootstrap.

## 2.4 Segmentasi paru

Varian segmentasi memakai PSPNet dari `torchxrayvision` untuk membuat mask paru pada resolusi 512×512. Mask dibersihkan dengan operasi morfologi, lalu dipakai untuk memotong citra ke kotak yang melingkupi kedua paru dengan margin 5%. Hasil crop di-resize ke 224×224 dan diberi CLAHE, sama seperti varian tanpa mask.

Dari 7.172 citra latih dan uji, 7.128 memakai mask dan 44 memakai citra penuh karena mask gagal QC. Seluruh 4.600 citra TBX11K memakai mask. Kedua varian memakai split yang sama, sehingga perbandingan tidak dipengaruhi perbedaan pembagian data.

## 2.5 Metrik evaluasi

Metrik yang dilaporkan adalah akurasi, balanced accuracy, sensitivitas, spesifisitas, F1 untuk kelas TB, dan AUC. Selain itu dihitung positive predictive value (PPV) dan negative predictive value (NPV) pada prevalensi 1% dan 5%. Akurasi dilaporkan bersama jumlah kesalahan agar tidak dibaca terpisah dari komposisi kelas.

## 2.6 Lingkungan eksperimen

Pipeline dijalankan di Kaggle Notebook dengan dua GPU T4 dan TensorFlow 2.21.0. Fitur deep diekstrak sekali dan disimpan sebagai cache, sehingga varian eksperimen dapat dijalankan ulang tanpa mengekstrak ulang 7.172 citra.

# 3. Hasil

## 3.1 Deduplikasi membuang 36 citra dari 7.208

: Tabel 2. Hasil deduplikasi tiga tahap.

| Tahap | Hasil |
| --- | --- |
| SHA-256 | 29 citra dibuang |
| Kandidat pHash (Hamming ≤ 8) | 15.748 pasang |
| Ditolak pemeriksaan piksel | 15.741 pasang |
| Duplikat terkonfirmasi | 7 citra dibuang |
| Total dibuang | 36 dari 7.208 (5 normal, 31 TB) |

Tidak ada duplikat berlabel berbeda dan tidak ada duplikat lintas sumber. Pemeriksaan piksel menolak 99,96% kandidat pHash, sehingga tahap ini mencegah penggabungan ribuan citra yang sebenarnya berbeda.

## 3.2 Data uji internal hampir tanpa kesalahan

: Tabel 3. Metrik pada data uji internal (1.076 citra).

| Fitur | Classifier | Akurasi | Sensitivitas | Spesifisitas | AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| deep (3 backbone) | LR | 0,999 | 0,998 | 1,000 | 1,000 |
| hybrid (deep+hand) | LR | 1,000 | 1,000 | 1,000 | 1,000 |
| deep (3 backbone) | SVM | 0,997 | 0,994 | 1,000 | 1,000 |
| handcrafted (LBP+Gabor) | SVM | 0,993 | 0,994 | 0,992 | 1,000 |
| deep (3 backbone) | RF | 0,988 | 0,975 | 0,998 | 1,000 |

Model utama, deep + LR, membuat satu kesalahan dari 1.076 citra. Hybrid + LR tidak membuat kesalahan. Interval kepercayaan 95% bootstrap untuk akurasi model utama adalah 0,997 sampai 1,000. Ambang Youden dari validasi (0,2985) memberi akurasi yang sama, 0,999, dengan sensitivitas 1,000 dan spesifisitas 0,998.

Hasil per sumber juga tinggi: PK 0,998 sampai 1,000 dan QUB 0,984 sampai 1,000. Titik terlemah adalah deep + RF pada QUB, dengan sensitivitas 0,904, yang berarti 10 dari 104 kasus TB di QUB terlewat.

## 3.3 Pertukaran sumber menjatuhkan akurasi ke sekitar 0,54

: Tabel 4. Uji lintas sumber dengan deep + LR dan kelas seimbang.

| Skema | n uji | Akurasi | Sensitivitas | Spesifisitas | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dalam QUB | 1.257 | 0,999 | 0,995 | 1,000 | 1,000 |
| Dalam PK | 895 | 0,998 | 0,997 | 1,000 | 1,000 |
| QUB ke PK | 1.018 | 0,536 | 0,957 | 0,116 | 0,864 |
| PK ke QUB | 1.380 | 0,553 | 0,928 | 0,178 | 0,743 |

Pada QUB ke PK, 487 dari 509 kasus TB tertangkap, tetapi 450 dari 509 citra normal juga disebut TB. Pada PK ke QUB, 567 dari 690 citra normal disebut TB. Model memindahkan hampir seluruh citra ke kelas positif ketika gaya citra berubah.

## 3.4 Uji luar TBX11K hanya menemukan 40 dari 800 kasus TB

: Tabel 5. Metrik uji luar pada seluruh TBX11K (4.600 citra).

| Fitur | Akurasi | Bal. acc | Sensitivitas | Spesifisitas | F1 (TB) | AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deep (3 backbone) | 0,832 | 0,523 | 0,050 | 0,996 | 0,094 | 0,609 |
| handcrafted (LBP+Gabor) | 0,820 | 0,507 | 0,029 | 0,986 | 0,053 | 0,438 |
| hybrid (deep+hand) | 0,830 | 0,515 | 0,031 | 0,998 | 0,060 | 0,564 |

Dengan deep, 40 kasus TB terdeteksi dan 760 terlewat. Di sisi lain, 14 dari 3.800 citra normal disebut TB. Sensitivitas 0,050 dan AUC 0,609 menunjukkan model hampir tidak memisahkan kelas pada sumber baru.

## 3.5 Segmentasi menaikkan sensitivitas luar tiga kali lipat

: Tabel 6. Perbandingan varian tanpa dan dengan segmentasi paru (model deep + LR).

| Metrik | Tanpa segmentasi | Dengan segmentasi | Selisih |
| --- | ---: | ---: | ---: |
| Akurasi internal | 0,999 | 0,997 | -0,002 |
| Sensitivitas internal | 0,998 | 0,994 | -0,004 |
| Spesifisitas internal | 1,000 | 1,000 | 0,000 |
| Akurasi TBX11K | 0,832 | 0,847 | +0,015 |
| Balanced acc TBX11K | 0,523 | 0,573 | +0,050 |
| Sensitivitas TBX11K | 0,050 | 0,154 | +0,104 |
| Spesifisitas TBX11K | 0,996 | 0,993 | -0,003 |
| AUC TBX11K | 0,609 | 0,703 | +0,094 |

![Gambar 1. Perbandingan tanpa dan dengan segmentasi paru pada lima metrik.](gambar/perbandingan_segmentasi.png){width=16cm}

Segmentasi memperbaiki semua metrik uji luar. Sensitivitas naik dari 0,050 menjadi 0,154, setara 3,1 kali, dan AUC naik dari 0,609 menjadi 0,703. Biaya di data internal kecil: akurasi turun 0,002 dan sensitivitas turun 0,004.

Perbaikan itu belum cukup. Dengan segmentasi, 677 dari 800 kasus TB tetap terlewat. Pada prevalensi 1%, PPV hanya 18,2%. Fitur handcrafted dengan mask memiliki AUC tertinggi (0,747), tetapi sensitivitasnya lebih rendah (0,111), sehingga bukan pengganti yang lebih baik.

## 3.6 CAM menunjukkan aktivasi di luar paru

![Gambar 2. Contoh CAM ResNet50 + LR pada data uji internal. Label 0 berarti normal dan 1 berarti TB.](gambar/cam_contoh.png){width=11cm}

Pada baris kedua, puncak aktivasi berada di sudut kiri atas, di luar tubuh pasien. Pada baris pertama dan ketiga, aktivasi menumpuk di bawah diafragma, bukan di lapang paru. Nilai `outside_share` untuk tiga contoh itu adalah 0,00, 0,04, dan 0,22. Angka ini menimbang massa aktivasi, sehingga titik kecil yang terang hanya menyumbang sedikit.

Pada run dengan mask, 985 dari 1.076 citra uji memiliki mask yang dapat dibandingkan. Rata-rata 38,7% aktivasi CAM jatuh di luar mask paru, dengan median 34,7%. Untuk ResNet50 + LR pada run itu, 468 kasus TB dan 596 citra normal terklasifikasi benar, dengan 5 alarm palsu dan 7 kasus TB terlewat.

## 3.7 PPV dan NPV pada prevalensi skrining

: Tabel 7. PPV dan NPV pada prevalensi 1% dan 5%.

| Model (sumber uji) | Sens | Spec | PPV 1% | PPV 5% | NPV 1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kaggle gabungan (deep+LR) | 0,998 | 0,9996 | 96,2% | 99,2% | 100,0% |
| TBX11K (deep+LR) | 0,050 | 0,996 | 11,2% | 39,7% | 99,0% |
| TBX11K + mask (deep) | 0,154 | 0,993 | 18,2% | 53,7% | 99,1% |
| PadChest (100 citra seimbang) | 0,200 | 0,920 | 2,5% | 11,6% | 99,1% |

: Tabel 8. Contoh penerapan pada 1.000 orang dengan prevalensi TB 1%.

| Model | TB terdeteksi (dari 10) | Alarm palsu (dari 990) | PPV |
| --- | ---: | ---: | ---: |
| Kaggle gabungan | 10,0 | 0,4 | 96,2% |
| TBX11K | 0,5 | 4,0 | 11,2% |
| TBX11K + mask | 1,5 | 6,9 | 18,2% |
| PadChest | 2,0 | 79,2 | 2,5% |

Baris PadChest berasal dari 50 citra TB dan 50 citra normal, bukan uji formal. Skrip `src/uji_padchest.py` menyatakan bahwa angka tersebut hanya berlaku untuk citra yang ditampilkan.

# 4. Pembahasan

: Tabel 9. Ringkasan diagnosis kegagalan model.

| Pengamatan | Angka kunci | Penjelasan |
| --- | --- | --- |
| Akurasi internal hampir sempurna | 0,999; CI 0,997 sampai 1,000 | Data uji berasal dari dua sumber yang sama dan label dapat ditebak dari gaya akuisisi |
| Akurasi luar tinggi tetapi sensitivitas rendah | 0,832; sens 0,050; bal. acc 0,523 | 82,6% citra TBX11K normal, sehingga model yang menjawab normal tetap terlihat akurat |
| Akurasi lintas sumber jatuh | 0,536; sens 0,957; spec 0,116 | Skor bergeser dan ambang 0,5 menyebut hampir semua citra sebagai TB |
| Segmentasi menolong sebagian | sens 0,154; AUC 0,703 | Bingkai dan artefak berkurang, tetapi perbedaan tekstur dan populasi tetap ada |

## 4.1 Akurasi internal 0,999 adalah artefak pengenalan sumber

QUB dan PK memiliki komposisi label yang berlawanan. QUB berisi 83,3% normal dan PK berisi 82,9% TB. Dalam data gabungan, model dapat mencapai akurasi tinggi dengan mengenali asal citra, karena asal citra hampir menentukan label. Ciri akuisisi seperti ukuran, kontras, bingkai, dan penanda rumah sakit menjadi jalan pintas yang lebih mudah dipelajari daripada pola TB.

Tiga bukti mendukung penjelasan ini. Pertama, CAM menumpuk di sudut citra dan di bawah diafragma, bukan di lapang paru. Pada run dengan mask, 38,7% aktivasi berada di luar paru. Kedua, model kehilangan performa saat sumber ditukar: akurasi jatuh dari 0,999 menjadi 0,536 dan 0,553. Ketiga, pola kegagalan berbalik arah. Di TBX11K model menyebut hampir semua citra normal, sedangkan pada pertukaran QUB dan PK model menyebut hampir semua citra TB. Arah yang berubah ini menunjukkan model bereaksi terhadap gaya citra, bukan terhadap tanda penyakit yang konsisten.

Deduplikasi bukan penyebab utama angka tinggi. Hanya 36 dari 7.208 citra dibuang (0,5%), dan tidak ada duplikat lintas sumber. Kebocoran yang tersisa berasal dari kemiripan distribusi dalam satu sumber, bukan dari salinan citra. Pembagian data juga dilakukan per citra, bukan per pasien, sehingga kemungkinan satu pasien muncul di data latih dan uji belum diperiksa.

## 4.2 Akurasi 0,832 di TBX11K menipu karena komposisi kelas

TBX11K berisi 3.800 citra normal dan 800 citra TB. Model yang selalu menjawab normal sudah memperoleh akurasi 0,826. Model deep memperoleh 0,832, hanya 0,6 poin lebih tinggi. Karena itu, akurasi 0,832 bukan bukti kemampuan mendeteksi TB.

Metrik yang lebih jujur menunjukkan kegagalan: sensitivitas 0,050, balanced accuracy 0,523, dan F1 kelas TB 0,094. Dari 800 kasus TB, 760 terlewat. Angka 0,832 muncul karena mayoritas citra memang normal, dan model memilih kelas mayoritas. Jadi ada dua mekanisme yang berbeda: akurasi internal tinggi karena model mengenali sumber, sedangkan akurasi luar tinggi karena kelas mayoritas normal. Keduanya menutupi sensitivitas yang rendah.

## 4.3 Akurasi jatuh ke 0,536 ketika ambang tidak lagi cocok

Pada pertukaran QUB dan PK, akurasi jatuh ke 0,536 dan 0,553. Sensitivitas tetap tinggi (0,957 dan 0,928), tetapi spesifisitas runtuh (0,116 dan 0,178). Model menyebut hampir semua citra sebagai TB, sehingga balanced accuracy setara tebakan.

AUC pada kondisi yang sama masih 0,864 dan 0,743. Artinya urutan skor masih membawa sebagian informasi, tetapi posisi skor bergeser terhadap ambang 0,5. Ambang yang dipilih pada satu sumber tidak berlaku di sumber lain. Kalibrasi ambang per sumber diperlukan sebelum skor probabilitas dipakai untuk keputusan.

Pola ini berbeda dari TBX11K. Di TBX11K model condong ke normal, sedangkan di pertukaran QUB dan PK model condong ke TB. Pergeseran skor bergantung pada arah dan besarnya perbedaan gaya citra, sehingga satu ambang global tidak cukup.

## 4.4 Segmentasi menghapus sebagian jalan pintas, bukan seluruhnya

Mask paru memotong bingkai, sudut citra, dan area di luar tubuh yang dipakai model sebagai jalan pintas. Hasilnya, sensitivitas luar naik 3,1 kali dan AUC naik 0,094, dengan biaya kecil di data internal. Ini menunjukkan bahwa sebagian keunggulan model sebelumnya berasal dari area di luar paru.

Sisa kegagalan berasal dari faktor lain. Perbedaan tekstur, dosis, dan populasi pasien antar rumah sakit tetap ada walaupun paru sudah dipotong. Selain itu, 38,7% aktivasi masih jatuh di luar mask paru, 44 citra latih memakai citra penuh karena mask gagal QC, dan hanya satu sumber uji luar yang tersedia. Sensitivitas 0,154 berarti 677 dari 800 kasus TB tetap terlewat, dan PPV pada prevalensi 1% hanya 18,2%. Segmentasi memperbaiki arah, tetapi belum menghasilkan model yang layak untuk skrining.

## 4.5 Akurasi bukan ringkasan yang tepat untuk skrining

Pada prevalensi rendah, jumlah orang sehat jauh lebih besar daripada jumlah penderita. Spesifisitas 0,996 terdengar tinggi, tetapi tetap menghasilkan 4 alarm palsu untuk setiap 1.000 orang, sementara 10 kasus TB hanya menghasilkan 0,5 deteksi. Akibatnya, PPV di TBX11K hanya 11,2%. Dengan mask, PPV naik ke 18,2%, masih jauh dari ambang yang berguna untuk keputusan klinis.

Karena itu, laporan hasil sebaiknya memakai sensitivitas, spesifisitas, balanced accuracy, dan PPV/NPV pada prevalensi yang dinyatakan. Akurasi mentah pada data tidak seimbang dapat menutupi kegagalan yang besar.

# 5. Keterbatasan

Uji luar yang benar-benar independen baru TBX11K. PadChest hanya dipakai sebagai demo 100 citra, sehingga belum memberi estimasi performa yang stabil. Pembagian data dilakukan per citra, bukan per pasien, dan metadata pasien belum diperiksa. Setiap konfigurasi dijalankan satu kali, dengan interval kepercayaan hanya dari bootstrap pada data uji.

Hasil segmentasi berasal dari run terpisah yang memakai LR untuk ketiga set fitur, sehingga perbandingan classifier lain pada varian mask belum tersedia. Sebanyak 44 citra latih memakai citra penuh karena mask gagal QC. Eksperimen fine-tune ResNet50 sudah disiapkan, tetapi belum menghasilkan metrik karena beberapa run gagal sebelum latihan dimulai; hasilnya tidak dimasukkan ke laporan ini.

# 6. Kesimpulan

1. Pipeline mencapai akurasi 0,999 pada data uji internal, tetapi angka ini tidak mengukur kemampuan mendeteksi TB. Label dan sumber citra hampir berkorelasi, dan CAM menunjukkan aktivasi di luar paru.
2. Pada uji luar TBX11K, sensitivitas hanya 0,050 dengan AUC 0,609. Akurasi 0,832 tetap tinggi karena 82,6% citra normal, sehingga akurasi menyesatkan.
3. Pertukaran sumber menjatuhkan akurasi ke 0,536 dan 0,553. Sensitivitas tetap tinggi, tetapi spesifisitas runtuh karena ambang 0,5 tidak lagi cocok.
4. Segmentasi paru menaikkan sensitivitas luar dari 0,050 ke 0,154 dan AUC dari 0,609 ke 0,703, dengan penurunan akurasi internal 0,002. Perbaikan ini nyata, tetapi belum cukup untuk skrining.
5. Evaluasi berikutnya perlu memakai balanced accuracy dan PPV/NPV, kalibrasi ambang per sumber, validasi per pasien, dan uji luar tambahan.

# Referensi

1. Rahman, T., et al. (2020). Reliable Tuberculosis Detection Using Chest X-ray With Deep Learning, Segmentation and Visualization. *IEEE Access*, 8, 191586–191601.
2. Mendeley Data. Tuberculosis Chest X-rays Images. DOI: 10.17632/8j2g3csprk.2.
3. TBX11K. Tuberculosis Chest X-ray Image Dataset. http://mmcheng.net/tb.
4. Bustos, A., Pertusa, A., Salinas, J. M., & de la Iglesia-Vayá, M. (2020). PadChest: A large chest x-ray image dataset with multi-label annotated reports. *Medical Image Analysis*, 66, 101797.
5. Kaggle. tuberculosis-tb-chest-xray-dataset; tuberculosis-chest-x-rays-images; tbx11k.

# Lampiran A. Berkas hasil dan reproduksi

: Tabel 10. Berkas yang menjadi sumber angka laporan.

| Isi | Berkas |
| --- | --- |
| Metrik internal dan per sumber | `out/hasil_kaggle.csv`, `out/metrik_per_sumber.csv` |
| Deduplikasi per kelas | `out/dedup_per_kelas.csv` |
| Uji luar TBX11K | `out/uji_luar_tbx11k.csv` |
| Uji lintas sumber | `.amp/in/scratch/uji_sumber.csv` |
| Hasil segmentasi paru | `.amp/in/scratch/seg.log`, cabang `segmentasi` |
| PPV, NPV, dan PadChest | `README.md`, `src/uji_padchest.py` |
| Gambar CAM | `out/cam_contoh.png` |
| Kode pipeline | `src/tb_pipeline.py`, `src/finetune.py`, `src/segment_lung.py` |

Perintah utama untuk mereproduksi hasil:

```bash
python src/tb_pipeline.py                      # tanpa mask
TB_LUNG_SEGMENT=1 python src/tb_pipeline.py    # dengan mask
python src/uji_sumber.py                       # uji lintas sumber
python src/finetune.py                         # fine-tune (belum ada metrik)
```
