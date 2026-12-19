# T-FAKE: Facial Landmark Detection pada Citra RGB dan Thermal Menggunakan CNN dan Domain-Adversarial Training

Tugas Besar mata kuliah **Deep Learning**, Program Studi Teknik Informatika.

| | |
|---|---|
| Nama | Muhammad Chris Rizky Yurangga Parlindungan |
| NIM | 41524110041 |
| Dosen Pengampu | Muhaimin Hasanudin, S.T., M.Kom. |

## Ringkasan

Proyek ini memprediksi **70 titik landmark wajah** pada tiga domain citra, yaitu **RGB**, **Thermal Cold**, dan **Thermal Warm**, menggunakan subset 1.000 pasangan ID dari dataset T-FAKE. Model berupa CNN dengan landmark regression head dan domain classifier yang dihubungkan melalui **Gradient Reversal Layer (GRL)**. Dua konfigurasi adaptive average pooling (1×1 dan 7×7) dibandingkan pada eksperimen final.

> **Catatan penting:** pada test set, model terpilih **belum mengungguli baseline bentuk landmark rata-rata** (lihat bagian Hasil). Proyek ini dilaporkan apa adanya, termasuk keterbatasannya.

## Dataset

- Sumber: subset 1.000 citra T-FAKE (RGB, Thermal Cold, Thermal Warm, dan anotasi 70 landmark sparse).
  - T-FAKE: https://github.com/phflot/tfake
  - FaceSynthetics (sumber citra RGB dan anotasi): https://github.com/microsoft/FaceSynthetics
- Label landmark pada citra thermal adalah **transferred labels** dari anotasi RGB, bukan anotasi thermal independen.
- Dataset **tidak disertakan** dalam repositori ini. T-FAKE diturunkan dari FaceSynthetics dan berlisensi CC BY-NC-SA 4.0 (non-komersial, dengan atribusi). Unduh dari tautan di atas.
- Pembagian data berdasarkan ID dengan seed 123: 700 training, 150 validation, 150 test.

## Metode

- **Preprocessing:** resize 224 × 224; citra thermal di-clip pada persentil 1 dan 99 lalu dinormalisasi; koordinat landmark dinormalisasi ke rentang 0–1.
- **Augmentasi (training saja):** brightness dan kontras acak (0,90–1,10) serta noise Gaussian (std 0,01). Tidak ada augmentasi geometri.
- **Arsitektur:** 4 blok Conv-BN-ReLU (32-64-128-256), adaptive average pooling (1×1 atau 7×7), shared FC 512, landmark head (140 keluaran, sigmoid), domain head melalui GRL. Jumlah parameter: 754.061 (pool 1×1) dan 7.045.517 (pool 7×7).
- **Training:** AdamW (lr 3e-4, weight decay 1e-4), batch 16, maksimum 30 epoch, ReduceLROnPlateau, early stopping (patience 7), gradient clipping 5,0, loss = Smooth L1 (landmark) + 0,2 × BCE (domain).
- **Pemilihan model:** validation macro pixel error; test set hanya dievaluasi sekali setelah konfigurasi dipilih.
- **Metrik:** mean pixel error (pada resolusi 224 × 224) dan NME (dinormalisasi diagonal bounding box ground truth).

## Hasil

**Validation (pemilihan konfigurasi)**

| Konfigurasi | Epoch berjalan | Best epoch | Validation macro error |
|---|---|---|---|
| pool1x1_improved | 13 | 6 | 23,9996 px |
| pool7x7_improved | 12 | 5 | 24,2127 px |

**Test set (model pool1x1_improved, epoch 6) dibanding baseline bentuk landmark rata-rata**

| Domain | Model (px) | Model (NME) | Baseline (px) | Baseline (NME) |
|---|---|---|---|---|
| RGB | 24,444 | 0,2427 | 23,118 | 0,2294 |
| Thermal Cold | 23,362 | 0,2318 | 23,118 | 0,2294 |
| Thermal Warm | 23,322 | 0,2314 | 23,118 | 0,2294 |
| **Macro** | **23,709** | **0,2353** | **23,118** | **0,2294** |

Baseline memprediksi bentuk landmark rata-rata dari data training untuk setiap citra, tanpa membaca isi citra. Error model lebih tinggi pada ketiga domain, dan visualisasi prediksi menunjukkan titik prediksi cenderung berupa pola wajah frontal yang tidak mengikuti pose kepala.

Contoh prediksi (hijau = ground truth, merah = prediksi):

![RGB](figures/test_pred_rgb.png)
![Thermal Cold](figures/test_pred_cold.png)
![Thermal Warm](figures/test_pred_warm.png)

## Keterbatasan

- Satu seed dan satu subset 1.000 ID; variasi antar-seed belum diketahui.
- Model belum melampaui baseline bentuk rata-rata, sehingga belum dapat dikatakan mempelajari lokasi landmark yang bergantung pada citra.
- Tidak ada eksperimen tanpa GRL dan akurasi domain classifier tidak diukur, sehingga kontribusi domain-adversarial training belum dapat dinilai.
- Label thermal adalah transferred labels; metrik thermal mengukur kesesuaian terhadap label tersebut.
- Belum dideploy sebagai aplikasi dan belum diuji pada citra thermal nyata.
- Nilai NME memakai normalisasi diagonal bounding box sehingga tidak sebanding langsung dengan publikasi lain.

## Struktur Repositori

```
.
├── README.md
├── TFAKE_DANN_Improved_Experiment.ipynb   # notebook lengkap (Google Colab)
├── results/
│   ├── final_test_results.json
│   ├── training_history_pool1x1.json
│   └── training_history_pool7x7.json
└── figures/
    ├── test_pred_rgb.png
    ├── test_pred_cold.png
    └── test_pred_warm.png
```

## Cara Menjalankan

1. Unduh subset T-FAKE dan unggah tiga arsip ke Google Drive pada folder `MyDrive/TFAKE_Dataset/`: `dataset_1000.zip`, `T-FAKE-cold_1000.zip`, dan `T-FAKE-warm_1000.zip`.
2. Buka `TFAKE_DANN_Improved_Experiment.ipynb` di Google Colab.
3. Jalankan seluruh sel dari atas ke bawah. Sel terakhir (A, B, C) menjalankan eksperimen final seed 123 dan menyimpan hasil ke `MyDrive/TFAKE_Dataset/experiments/final_split_seed123/`. Eksperimen final dijalankan pada CPU.
4. Sel visualisasi dan baseline bentuk rata-rata dijalankan setelah sel C, karena memakai variabel `FINAL_BASE_DIR` dan `test_ids_final`.

Library utama: Python, PyTorch, NumPy, Pillow, Matplotlib (versi tidak dikunci).

## Referensi

- P. Flotho, M. Piening, A. Kukleva, G. Steidl, "T-FAKE: Synthesizing Thermal Images for Facial Landmarking," CVPR 2025, pp. 26356–26366.
- E. Wood et al., "Fake it till you make it: Face analysis in the wild using synthetic data alone," ICCV 2021.
- Y. Ganin et al., "Domain-adversarial training of neural networks," JMLR, vol. 17, no. 59, 2016.
