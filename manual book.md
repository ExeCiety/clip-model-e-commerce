# Manual Book

## 1. Deskripsi Aplikasi
Aplikasi ini merupakan experimen untuk membangun dan mengevaluasi model pencarian gambar produk berbasis CLIP dan FAISS. Dataset produk diolah dari JSON ke CSV, model dilatih, database embedding dibuat, dan evaluasi dilakukan menggunakan ground truth.

## 2. Struktur Folder
- `dataset/` : Berisi data mentah dan hasil olahan (JSON, CSV, ground truth).
- `src/` : Berisi script utama untuk konversi data, training, pembuatan database, dan evaluasi.
- `image_queries/` : Berisi gambar-gambar query untuk evaluasi.

## 3. Penjelasan Script
### 1_skripsi_convert_response_products_to_csv.py
- Fungsi: Mengubah data produk dari JSON ke CSV.
- Input: `dataset/response-all-products-14-06-2025.json`
- Output: `dataset/products.csv`
- Catatan: Jalankan di Google Colab.

### 2_skripsi_train_model.py
- Fungsi: Melatih model CLIP dengan data produk.
- Input: `dataset/products.csv`
- Output: Model terlatih di folder model.
- Catatan: Script ini untuk Google Colab, pastikan library terinstal dan Google Drive sudah di-mount.

### 3_skripsi_faiss_db_search_function.py
- Fungsi: Membuat database FAISS dari embedding gambar produk.
- Input: Model terlatih, `dataset/products.csv`
- Output: FAISS index dan metadata.
- Catatan: Jalankan di Google Colab, pastikan library dan Drive sudah siap.

### 4_skripsi_evaluation.py
- Fungsi: Evaluasi performa pencarian gambar produk.
- Input: FAISS index, metadata, ground truth, gambar query.
- Output: Hasil evaluasi (akurasi, dsb).
- Catatan: Jalankan di Google Colab.

## 4. Penjelasan Dataset
- `response-all-products-14-06-2025.json`: Data produk mentah.
- `products.csv`: Data produk siap pakai untuk training dan pencarian.
- `ground_truth.json`: Pasangan query dan id relevan untuk evaluasi.

## 5. Cara Evaluasi
1. Pastikan semua file model, index, dan metadata sudah tersedia.
2. Jalankan `4_skripsi_evaluation.py` di Google Colab.
3. Hasil evaluasi akan muncul di output Colab.

## 6. Troubleshooting
- Pastikan path file sudah benar.
- Jika error download gambar, cek koneksi internet.
- Jika library belum terinstal, jalankan perintah `pip install` sesuai kebutuhan.

---

## 7. Referensi
- Source code dan dokumentasi tambahan dapat diakses di GitHub:
  [https://github.com/ExeCiety/clip-model-e-commerce](https://github.com/ExeCiety/clip-model-e-commerce)
