# Panduan Aplikasi Clustering Ulasan Roblox

**Coba aplikasinya:** https://roblox-review-clustering.streamlit.app/

## Daftar isi

1. [Pendahuluan](#1-pendahuluan)
2. [Cara menjalankan aplikasi](#2-cara-menjalankan-aplikasi)
3. [Cara menggunakan aplikasi](#3-cara-menggunakan-aplikasi)
4. [Hasil pengelompokan](#4-hasil-pengelompokan)
5. [Kendala dan keterbatasan](#5-kendala-dan-keterbatasan)

## 1. Pendahuluan

Aplikasi ini mengelompokkan ulasan pengguna Roblox di Google Play Store berdasarkan kemiripan isinya. Dengan pengelompokan ini, pokok bahasan ulasan dapat diketahui tanpa membacanya satu per satu.

Aplikasi ini merupakan prototype untuk Final Project mata kuliah Text Mining dan dibangun dengan Streamlit. Data berasal dari ulasan periode 5–18 Desember 2025 yang tersedia di [Zenodo](https://zenodo.org/records/17982361) dengan lisensi CC BY 4.0.

Pengolahan setiap ulasan terdiri atas empat tahap:

1. **Preprocessing:** teks dibersihkan, kata tidak baku diseragamkan, kata umum dibuang, dan imbuhan dihilangkan (stemming).
2. **TF-IDF:** teks diubah menjadi angka yang menunjukkan seberapa penting tiap kata.
3. **LSA:** angka tersebut diringkas menjadi 100 komponen utama.
4. **K-Means:** ulasan dimasukkan ke salah satu dari 6 cluster (kelompok) yang pusatnya paling dekat.

## 2. Cara menjalankan aplikasi

Cara termudah adalah membuka [aplikasi online](https://roblox-review-clustering.streamlit.app/) tanpa instalasi.

Untuk menjalankan di komputer sendiri, gunakan Python 3.13, yaitu versi yang dipakai saat model dibuat.

1. Unduh atau ekstrak proyek, lalu buka terminal pada folder proyek.
2. Buat lingkungan virtual (disarankan): `python -m venv .venv`
3. Aktifkan lingkungan virtual. Windows: `.venv\Scripts\activate`. macOS atau Linux: `source .venv/bin/activate`
4. Pasang library: `pip install -r requirements.txt`
5. Jalankan aplikasi: `streamlit run app.py`
6. Jika browser tidak terbuka otomatis, buka `http://localhost:8501`.

Aplikasi dihentikan dengan menekan `Ctrl+C` di terminal. Susunan folder tidak boleh diubah karena model dibaca dari folder `model/` dan data dari folder `data/`.

## 3. Cara menggunakan aplikasi

Aplikasi memiliki empat menu (tab) di bagian atas halaman.

### 3.1 Prediksi ulasan

Menu ini digunakan untuk memeriksa satu ulasan.

![Tampilan menu Prediksi ulasan](images/1-prediksi-ulasan.png)

**Langkah:**

1. Pilih salah satu contoh, atau pilih **(tulis sendiri)** lalu ketik pada kotak **Ulasan**.
2. Klik **Prediksi cluster**.

**Hasil yang ditampilkan:**

- **Setelah preprocessing:** kata-kata yang tersisa setelah teks diolah.
- **Kotak hijau:** nomor dan nama cluster.
- **Kata kunci cluster:** kata yang paling mewakili cluster tersebut.
- **Grafik jarak:** kedekatan ulasan dengan tiap cluster. Batang **paling pendek** adalah cluster terpilih.

### 3.2 Prediksi file CSV

Menu ini digunakan untuk memproses banyak ulasan sekaligus.

![Tampilan menu Prediksi file CSV](images/2-prediksi-csv.png)

**Langkah:**

1. Siapkan file CSV (pemisah koma, format UTF-8) yang memiliki kolom teks ulasan.
2. Klik **Upload** dan pilih file.
3. Pilih **Kolom teks ulasan**. Kolom bernama `original_text` akan terpilih otomatis.
4. Klik **Prediksi semua**.
5. Klik **Unduh hasil (CSV)** untuk menyimpan hasilnya.

Contoh isi file:

```csv
original_text
sering ngelag padahal wifi lancar
banyak bug tolong diperbaiki min
tolong kembalikan robux saya
game nya seru bisa mabar sama teman
```

**Hasil yang ditampilkan:** grafik jumlah ulasan per cluster dan tabel berisi teks asli, teks bersih, serta nama cluster. File unduhan juga memuat nomor cluster.

### 3.3 Jelajahi cluster

Menu ini digunakan untuk melihat gambaran setiap cluster. Bagian atas menampilkan grafik jumlah ulasan, grafik rata-rata rating, dan tabel ringkasan.

![Ringkasan seluruh cluster](images/3a-jelajahi-cluster.png)

Bagian bawah menampilkan rincian satu cluster.

![Rincian satu cluster](images/3b-detail-cluster.png)

**Langkah:**

1. Gulir ke bawah, lalu pilih cluster pada **Pilih cluster**.
2. Perhatikan kata kunci, jumlah ulasan, rating rata-rata, dan persentase rating 1–2.
3. Jika perlu, ketik kata pada kotak pencarian untuk menyaring ulasan.

Tabel menampilkan paling banyak 20 ulasan acak. Kolom `score` adalah rating dari pengguna.

### 3.4 Evaluasi model

Menu ini menyajikan hasil pengujian model dan hanya untuk dibaca.

![Tampilan menu Evaluasi model](images/4-evaluasi-model.png)

- **Pemilihan jumlah cluster (k):** grafik dan tabel metrik untuk k = 2 sampai 12.
- **Perbandingan algoritma:** K-Means, Agglomerative (Ward), dan NMF.
- **Perbandingan skenario:** pengaruh cara representasi teks dan preprocessing.
- **Cluster vs Aspect:** perbandingan dengan label aspek bawaan dataset. Label ini tidak digunakan saat pengelompokan.

Model memakai k = 6, yaitu k terkecil (minimal 3) yang cluster terbesarnya tidak lebih dari 40% ulasan.

## 4. Hasil pengelompokan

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
| Library gagal dipasang atau model gagal dimuat | Versi Python atau library tidak sama | Gunakan Python 3.13 dan versi pada `requirements.txt` |
| Pesan "roblox_model.joblib versi lama" | File model tidak memiliki data `centroid_asli` | Jalankan ulang notebook revisi (sel 6.7), lalu ganti file model |
| Pesan "Tidak ada kata yang dikenali model" | Ulasan berbahasa Inggris, huruf acak, atau kata di luar data latih | Tulis ulasan berbahasa Indonesia yang lebih jelas |
| Keterangan hasil "kurang andal" | Kurang dari 3 kata tersisa setelah preprocessing | Tambahkan rincian pada ulasan |

### 5.2 Keterbatasan model

- Satu ulasan hanya masuk ke satu cluster, meskipun membahas beberapa masalah.
- Cluster 5 merupakan cluster campuran sekaligus yang terbesar, sehingga isinya perlu diperiksa sebelum ditarik kesimpulan.
- Batas antar cluster kurang tegas (nilai silhouette sekitar 0,095), sehingga hasilnya sebaiknya dipakai sebagai gambaran awal.
- Model hanya dilatih dengan ulasan selama dua minggu, sehingga topik baru mungkin tidak dikenali.
