# Klasifikasi Kondisi Papan Tulis Ruang Kelas Menggunakan Pipeline Pengolahan Citra Digital 3-Kanal dan Transfer Learning MobileNetV2

Sistem otomatis berbasis Pengolahan Citra Digital (PCD) dan Visi Komputer untuk mengklasifikasikan kondisi papan tulis (*whiteboard*) di ruang perkuliahan menjadi dua kategori: **Bersih** dan **Penuh Tulisan**. Proyek ini disusun sebagai Tugas Akhir mata kuliah **Pengolahan Citra Digital dan Visi Komputer**, Fakultas Ilmu Komputer (FILKOM), Universitas Brawijaya.

---

## 👥 Anggota Kelompok
* **Ahmad Ibrahim** — Perumusan masalah dan perancangan arsitektur *pipeline* sistem; pelabelan serta finalisasi 116 dataset primer; pelaksanaan EDA dan analisis histogram; implementasi seluruh tahapan PCD (segmentasi ROI, *Gamma*, CLAHE, morfologi, *Canny*) dan ekstraksi 7 fitur tabular; pelatihan serta evaluasi model ML (*Random Forest* & SVM) dan DL (*MobileNetV2* 3-kanal); uji ablasi, analisis error, pengembangan antarmuka Gradio, serta penyusunan laporan dan materi presentasi.
* **Muhammad Dustin Hazeldo Tolle** — Akuisisi dan pengumpulan sampel data primer citra papan tulis di ruang perkuliahan Universitas Brawijaya (tahap Progress 1 dan Progress 2) serta verifikasi kelengkapan dokumentasi dataset.
* **Kalistus Jalu Viranggono** — Akuisisi dan pengumpulan sampel data primer awal citra papan tulis di ruang perkuliahan Universitas Brawijaya (tahap Progress 1) serta dukungan dokumentasi pengujian.

---

## 📂 Struktur Repositori
```text
project-pcd-papan-tulis/
├── Project_PCD.ipynb                   # Notebook utama (PCD, ML, DL, Ablation Study & Gradio)
├── fitur_papan_tulis_final.csv         # Hasil ekstraksi 7 fitur tabular dari 116 citra primer
├── tabel_evaluasi_progress3.csv        # Rekap hasil perbandingan PCD+ML, Raw+DL, dan PCD+DL
├── tabel_ablation_final.csv            # Hasil uji ablasi komponen pipeline PCD
├── best_mobilenet_pcd.pth              # Bobot model terlatih MobileNetV2 (Input 3-Kanal PCD)
├── perbandingan_pcd.png                # Visualisasi perbandingan 8 tahap/skenario preprocessing
├── perbandingan_histogram.png          # Grafik distribusi intensitas piksel (Bersih vs Penuh)
├── hasil_segmentasi_roi.png            # Visualisasi pemotongan ROI otomatis papan tulis
├── confusion_matrix_baseline.png       # Confusion Matrix Random Forest & SVM
├── feature_importance.png              # Grafik tingkat kepentingan 7 fitur tabular
├── analisis_error_progress3.png        # Visualisasi contoh prediksi & skor confidence test set
├── demo_gradio.png                     # Tangkapan layar prototipe web interaktif Gradio
└── README.md                           # Dokumentasi proyek

```

---

## 📊 Dataset Primer & Tautan Akses

* **Sumber Data:** Akuisisi mandiri oleh kelompok pada periode November 2026, terdiri dari **78 citra** di ruang kelas Universitas Brawijaya dan **38 citra** pelengkap di ruang belajar luar Universitas Brawijaya untuk memperkaya variasi pencahayaan serta jenis papan tulis.
* **Jumlah & Komposisi:** **116 citra** seimbang (**58 Bersih** dan **58 Penuh Tulisan**).
* **Skema Pembagian Data (`random_state=42`):** 80% Training (92 citra), 10% Validation (12 citra), dan 10% Testing (12 citra).
* **Akses Publik Dataset Primer (Google Drive):** [Buka Folder Dataset Primer](https://drive.google.com/drive/folders/1eeGiE2FZHIWfWkcct7l2kVMkGEqqNlT8?usp=sharing)

---

## ⚙️ Arsitektur Pipeline Sistem

1. **Segmentasi ROI Otomatis:** Deteksi kontur tepi dan pemotongan margin tepi 4% untuk menghilangkan bingkai aluminium papan dan latar belakang ruangan.
2. **Rangkaian Prapemrosesan PCD:**
* *Resize* & Konversi *Grayscale*
* *Gamma Correction* ($\gamma = 0.8$) untuk meredam pantulan lampu neon (*glare*)
* *CLAHE* (`clipLimit=2.0`, `grid=(8,8)`) untuk meningkatkan kontras lokal tulisan spidol
* *Adaptive Gaussian Thresholding* (`blockSize=25`, `C=10`)
* Operasi Morfologi (*Opening* & *Closing* dengan kernel $3\times 3$)
* *Canny Edge Detection* (`threshold1=50`, `threshold2=150`)


3. **Dua Jalur Pemodelan:**
* **PCD + Machine Learning:** Ekstraksi 7 fitur statistik-struktural (`mean`, `std`, `skewness`, `entropy`, `edge_density`, `ink_ratio`, `num_components`) untuk melatih *Random Forest* dan *SVM (RBF Kernel)*.
* **PCD + Deep Learning:** Konstruksi citra komposit 3-kanal (**Kanal 1: CLAHE**, **Kanal 2: Morphology**, **Kanal 3: Canny Edges**) sebagai input *Transfer Learning* **MobileNetV2**.



---

## 📈 Ringkasan Hasil Evaluasi

### 1. Perbandingan Utama (`Test Set`: 12 Citra Terkunci)

| Pendekatan | Jenis Input | Accuracy | Macro F1-Score |
| --- | --- | --- | --- |
| **PCD + ML (Random Forest)** | 7 Fitur Tabular | `1.0000` (100%) | `1.0000` |
| **PCD + ML (SVM RBF)** | 7 Fitur Tabular | `1.0000` (100%) | `1.0000` |
| **Raw Image + DL (MobileNetV2)** | Citra RGB Asli | `0.9167` (91,67%) | `0.9161` |
| **PCD + DL (MobileNetV2)** | **Citra 3-Kanal PCD** | **`1.0000` (100%)** | **`1.0000`** |

> **Temuan Utama:** Integrasi *pipeline* PCD 3-kanal meningkatkan akurasi MobileNetV2 sebesar **+8,33%** ($\Delta F1 = +0.0839$) dibandingkan penggunaan citra mentah tanpa prapemrosesan.

### 2. Hasil *Ablation Study* (Analisis Pengaruh Komponen PCD)

| Skenario Ablasi | Accuracy | Macro F1-Score |
| --- | --- | --- |
| 1. ROI Saja (Tanpa Filter PCD) | `0.5000` | `0.3333` |
| 2. ROI + Gamma + CLAHE Saja | `0.5000` | `0.3333` |
| 3. Tanpa Canny Edge (CLAHE + Morph) | `0.8333` | `0.8286` |
| **4. Full Pipeline PCD (3-Kanal Lengkap)** | **`1.0000`** | **`1.0000`** |

---

## 🚀 Cara Menjalankan Proyek

1. Klik lencana **Open in Colab** di bagian atas berkas `Project_PCD.ipynb` pada repositori ini.
2. Hubungkan Google Drive Anda dan sesuaikan variabel `DATASET_PATH` mengarah ke folder dataset primer.
3. Jalankan seluruh sel secara berurutan (**Runtime $\rightarrow$ Run all**) untuk mereproduksi ekstraksi fitur, pelatihan model, uji ablasi, hingga meluncurkan antarmuka web interaktif **Gradio**.
4. *(Opsional - Inferensi Cepat)* Untuk langsung menjalankan demo tanpa melatih ulang model, muat bobot `best_mobilenet_pcd.pth` yang tersedia di repositori ini sebelum menjalankan sel Gradio.

```

```
