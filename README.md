# Clustering Ulasan Aplikasi Roblox

Final Project mata kuliah Text Mining: pengelompokan (*text clustering*) ulasan aplikasi Roblox di Google Play Store menggunakan TF-IDF, LSA, dan K-Means, beserta prototype Streamlit.

## Isi repositori

```
├── app.py                      # aplikasi Streamlit
├── preprocessing.py            # preprocessing teks (identik dengan notebook)
├── requirements.txt
├── model/
│   ├── roblox_model.joblib         # vectorizer TF-IDF, SVD (LSA), centroid, nama cluster
│   ├── preprocessing_config.json   # kamus slang, frasa Roblox, stopword, dll.
│   └── stem_cache.json             # hasil stemming Sastrawi (agar aplikasi cepat)
├── data/
│   ├── ulasan_clustered.csv        # ulasan hasil clustering (untuk tab Jelajahi)
│   ├── ringkasan_cluster.csv
│   ├── evaluasi_k.csv, evaluasi_algoritma.csv, evaluasi_skenario.csv
│   └── cluster_vs_aspect.csv
└── notebook/
    └── FP_TM_Roblox.ipynb   # seluruh proses penelitian
```

## Alur metode

1. **Data cleaning:** hapus duplikat, ulasan < 3 kata, dan ulasan berbahasa Inggris murni.
2. **Preprocessing:** case folding, cleaning, penggabungan frasa khas Roblox (mis. *top up*, *Fish It*, *Grow a Garden*), normalisasi slang, stopword removal (negasi dipertahankan), stemming Sastrawi.
3. **Representasi:** TF-IDF unigram + bigram.
4. **Clustering:** LSA 100 komponen + normalisasi L2, lalu K-Means (k = 6, `n_init=50`).
5. **Evaluasi:** silhouette, Davies-Bouldin, Calinski-Harabasz, coherence NPMI, dan stabilitas antar seed (ARI).

Label `Aspect`, `label`, dan rating **tidak** dipakai sebagai input clustering, hanya untuk analisis setelahnya.

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fitur aplikasi

- **Prediksi ulasan:** tulis satu ulasan untuk melihat hasil preprocessing dan cluster-nya.
- **Prediksi file CSV:** unggah banyak ulasan sekaligus, lalu unduh hasilnya.
- **Jelajahi cluster:** jumlah ulasan, rating, kata kunci, dan contoh ulasan tiap cluster.
- **Evaluasi model:** tabel pemilihan k, perbandingan algoritma, dan perbandingan skenario.

## Dataset

Roblox App Reviews for Aspect-Based Sentiment Analysis (Multilingual ID/EN), Zenodo: https://zenodo.org/records/17982361, lisensi CC BY 4.0. Berisi 20.000 ulasan Google Play periode 5–18 Desember 2025.

## Tim

- Naomy Athaya Jovany (5052241002)
- Riska Karina Tarigan (5052241028)
- Shafa Agnia Ramadhani (5052241029)
- Agata Corinna Widyawati (5052241036)
