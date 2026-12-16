# Panduan Aplikasi Clustering Ulasan Roblox

## 1. Pendahuluan

Aplikasi ini mengelompokkan ulasan pengguna Roblox di Google Play Store berdasarkan kemiripan isinya. Dengan pengelompokan ini, pokok bahasan ulasan dapat diketahui tanpa membacanya satu per satu.

Aplikasi ini merupakan prototype untuk Final Project mata kuliah Text Mining dan dibangun dengan Streamlit. Data berasal dari ulasan periode 5–18 Desember 2025 yang tersedia di [Zenodo](https://zenodo.org/records/17982361) dengan lisensi CC BY 4.0.

Pengolahan setiap ulasan terdiri atas empat tahap:

1. **Preprocessing:** teks dibersihkan, kata tidak baku diseragamkan, kata umum dibuang, dan imbuhan dihilangkan (stemming).
2. **TF-IDF:** teks diubah menjadi angka yang menunjukkan seberapa penting tiap kata.
3. **LSA:** angka tersebut diringkas menjadi 100 komponen utama.
4. **K-Means:** ulasan dimasukkan ke salah satu dari 6 cluster (kelompok) yang pusatnya paling dekat.

## 2. Cara menjalankan aplikasi

Aplikasi membutuhkan Python 3.13, yaitu versi yang digunakan saat model dibuat.

1. Ekstrak file zip, lalu buka terminal pada folder `roblox-clustering-streamlit`.
2. Buat lingkungan virtual (disarankan): `python -m venv .venv`
3. Aktifkan lingkungan virtual. Windows: `.venv\Scripts\activate`. macOS atau Linux: `source .venv/bin/activate`
4. Pasang library yang dibutuhkan: `pip install -r requirements.txt`
5. Jalankan aplikasi: `streamlit run app.py`
6. Jika browser tidak terbuka otomatis, buka alamat `http://localhost:8501`.

Aplikasi dihentikan dengan menekan `Ctrl+C` di terminal. Susunan folder tidak boleh diubah karena model dibaca dari folder `model/` dan data dari folder `data/`.

## 3. Cara menggunakan aplikasi

Aplikasi memiliki empat menu (tab) di bagian atas halaman.

### 3.1 Prediksi ulasan

Menu ini digunakan untuk memeriksa satu ulasan.

1. Pilih salah satu contoh, atau pilih **(tulis sendiri)** lalu ketik pada kotak **Ulasan**.
2. Klik tombol **Prediksi cluster**.
3. Perhatikan hasilnya: teks setelah preprocessing, nama cluster, kata kunci, dan grafik jarak.

Sebagai contoh, ulasan "tolong kembalikan robux saya, item avatar yang aku beli dihapus" diproses menjadi `kembali robux item avatar beli hapus`. Ulasan ini masuk ke cluster 1, **Item hilang & Robux tidak dikembalikan**. Pada grafik jarak, cluster terpilih adalah yang batangnya **paling pendek**.

### 3.2 Prediksi file CSV

Menu ini digunakan untuk memproses banyak ulasan sekaligus.

1. Siapkan file CSV (pemisah koma, format UTF-8) yang memiliki kolom teks ulasan.
2. Unggah file, lalu pilih **Kolom teks ulasan**. Kolom bernama `original_text` akan terpilih otomatis.
3. Klik tombol **Prediksi semua**.
4. Periksa grafik dan tabel hasil, lalu klik **Unduh hasil (CSV)**.

File hasil memuat kolom asli dan tiga kolom tambahan: `teks_bersih`, `cluster`, dan `nama_cluster`. Berikut contoh isi file masukan:

```csv
original_text
sering ngelag padahal wifi lancar
banyak bug tolong diperbaiki min
```

### 3.3 Jelajahi cluster

Menu ini digunakan untuk melihat gambaran setiap cluster.

1. Bandingkan jumlah ulasan dan rata-rata rating antar cluster melalui grafik dan tabel ringkasan.
2. Pilih satu cluster untuk melihat kata kunci, jumlah ulasan, rata-rata rating, dan persentase rating 1–2.
3. Jika perlu, ketik kata pada kotak pencarian untuk menyaring ulasan.

Tabel menampilkan paling banyak 20 ulasan yang diambil secara acak.

### 3.4 Evaluasi model

Menu ini menyajikan hasil pengujian model dan hanya untuk dibaca.

- **Pemilihan jumlah cluster (k):** nilai metrik untuk setiap pilihan jumlah cluster.
- **Perbandingan algoritma:** K-Means, Agglomerative (Ward), dan NMF.
- **Perbandingan skenario:** pengaruh cara representasi teks dan preprocessing.
- **Cluster vs Aspect:** perbandingan dengan label aspek bawaan dataset. Label ini tidak digunakan saat pengelompokan.

## 4. Hasil pengelompokan

Model menghasilkan enam cluster: dua berisi pujian, tiga berisi keluhan yang spesifik, dan satu berisi campuran.

| No | Cluster | Jumlah ulasan | Rating rata-rata | Rating 1–2 |
| --- | --- | --- | --- | --- |
| 0 | Bug & permintaan perbaikan | 481 | 2,90 | 44% |
| 1 | Item hilang & Robux tidak dikembalikan | 985 | 1,51 | 86% |
| 2 | Pujian: seru & mabar | 1.277 | 4,78 | 3% |
| 3 | Lag & performa | 547 | 3,18 | 38% |
| 4 | Pujian: bagus & banyak map | 1.186 | 4,44 | 9% |
| 5 | Campuran: akun, login, update & lainnya | 2.884 | 2,92 | 47% |

Judul aplikasi mencantumkan 7.364 ulasan, sedangkan jumlah pada tabel adalah 7.360. Sebanyak 4 ulasan tidak masuk ke cluster mana pun (diberi kode -1).

Nama cluster menunjukkan topik ulasan, bukan penilaian positif atau negatif. Contohnya, ulasan "tidak lag lancar" tetap masuk ke **Lag & performa** karena membahas performa.

## 5. Kendala dan keterbatasan

### 5.1 Kendala yang mungkin muncul

| Kendala | Penyebab | Solusi |
| --- | --- | --- |
| Library gagal dipasang atau model gagal dimuat | Versi Python atau library tidak sama dengan versi saat model dibuat | Gunakan Python 3.13 dan versi pada `requirements.txt` |
| Muncul pesan "roblox_model.joblib versi lama" | File model tidak memiliki data `centroid_asli` | Jalankan ulang notebook revisi (sel 6.7), lalu ganti file model |
| Muncul pesan "Tidak ada kata yang dikenali model" | Ulasan berbahasa Inggris, berisi huruf acak, atau memakai kata di luar data latih | Tulis ulasan berbahasa Indonesia yang lebih jelas |
| Muncul keterangan hasil "kurang andal" | Ulasan hanya menyisakan kurang dari 3 kata setelah preprocessing | Tambahkan rincian pada ulasan |

### 5.2 Keterbatasan model

- Satu ulasan hanya masuk ke satu cluster, meskipun membahas beberapa masalah.
- Cluster 5 merupakan cluster campuran sekaligus yang terbesar, sehingga isinya perlu diperiksa sebelum ditarik kesimpulan.
- Batas antar cluster kurang tegas (nilai silhouette sekitar 0,095), sehingga hasilnya sebaiknya dipakai sebagai gambaran awal.
- Model hanya dilatih dengan ulasan selama dua minggu, sehingga topik baru mungkin tidak dikenali.