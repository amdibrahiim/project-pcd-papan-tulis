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
