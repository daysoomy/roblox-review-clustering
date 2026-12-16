"""Prototype Streamlit — Clustering Ulasan Aplikasi Roblox (FP Text Mining).

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import Normalizer

from preprocessing import Preprocessor

BASE = Path(__file__).parent
MODEL_DIR = BASE / 'model'
DATA_DIR = BASE / 'data'

st.set_page_config(page_title='Clustering Ulasan Roblox', page_icon='🎮', layout='wide')


# ---------------------------------------------------------------------------
# Memuat model & data (di-cache agar hanya dimuat sekali, bukan setiap klik)
# ---------------------------------------------------------------------------
@st.cache_resource
def muat_model():
    model = joblib.load(MODEL_DIR / 'roblox_model.joblib')
    if 'centroid_asli' not in model:
        st.error('roblox_model.joblib versi lama: jalankan ulang notebook revisi (sel 6.7) lalu ganti file model.')
        st.stop()
    pp = Preprocessor(MODEL_DIR / 'preprocessing_config.json', MODEL_DIR / 'stem_cache.json')
    return model, pp


@st.cache_data
def muat_data():
    ulasan = pd.read_csv(DATA_DIR / 'ulasan_clustered.csv')
    ringkasan = pd.read_csv(DATA_DIR / 'ringkasan_cluster.csv')
    evaluasi = {
        'k': pd.read_csv(DATA_DIR / 'evaluasi_k.csv', index_col=0),
        'algoritma': pd.read_csv(DATA_DIR / 'evaluasi_algoritma.csv', index_col=0),
        'skenario': pd.read_csv(DATA_DIR / 'evaluasi_skenario.csv', index_col=0),
        'aspect': pd.read_csv(DATA_DIR / 'cluster_vs_aspect.csv', index_col=0),
    }
    return ulasan, ringkasan, evaluasi


@st.cache_data
def kata_kunci_cluster(_model, teks_bersih, labels, n=12):
    """Kata dengan rata-rata bobot TF-IDF tertinggi per cluster (sama dengan notebook)."""
    X = _model['vectorizer'].transform(teks_bersih)
    nama = _model['vectorizer'].get_feature_names_out()
    hasil = {}
    for c in sorted(set(labels) - {-1}):
        bobot = np.asarray(X[labels == c].mean(axis=0)).ravel()
        hasil[c] = [nama[i] for i in bobot.argsort()[::-1][:n]]
    return hasil


def prediksi(teks_asli, model, pp):
    """Ulasan mentah -> preprocessing -> TF-IDF -> LSA (+L2) -> centroid dengan jarak Euclidean terdekat.
    Cara ini sama dengan cara K-Means menetapkan cluster saat pelatihan."""
    bersih = pp.preprocess(teks_asli)
    x = model['vectorizer'].transform([bersih])
    if x.nnz == 0:
        return {'bersih': bersih, 'cluster': -1, 'nama': '(tidak ada kata yang dikenali)', 'jarak': None}
    z = Normalizer().fit_transform(model['svd'].transform(x))
    jarak = np.sqrt(((z - model['centroid_asli']) ** 2).sum(axis=1))
    c = int(jarak.argmin())
    return {'bersih': bersih, 'cluster': c, 'nama': model['nama_cluster'][c], 'jarak': jarak}


model, pp = muat_model()
ulasan, ringkasan, evaluasi = muat_data()
NAMA = model['nama_cluster']
KATA = kata_kunci_cluster(model, ulasan['text_with_stemming'], ulasan['cluster'].to_numpy())

# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
st.title('🎮 Clustering Ulasan Aplikasi Roblox')
st.caption(f"{len(ulasan):,} ulasan Google Play (5–18 Des 2025) · TF-IDF + LSA + {model['algoritma']} "
           f"(k = {model['k']}) · Data: Zenodo record 17982361 (CC BY 4.0)")

tab_satu, tab_banyak, tab_jelajah, tab_model = st.tabs(
    ['🔍 Prediksi ulasan', '📄 Prediksi file CSV', '📊 Jelajahi cluster', '⚙️ Evaluasi model'])

# --- Tab 1: satu ulasan -----------------------------------------------------
with tab_satu:
    contoh = ['tolong kembalikan robux saya, item avatar yang aku beli dihapus',
              'game nya seru banget bisa mabar sama teman, apalagi fish it',
              'sering ngelag padahal wifi lancar', 'banyak bug tolong diperbaiki min']
    pilihan = st.selectbox('Pilih contoh atau tulis sendiri di bawah:', ['(tulis sendiri)'] + contoh)
    teks = st.text_area('Ulasan', value='' if pilihan == '(tulis sendiri)' else pilihan, height=110)

    if st.button('Prediksi cluster', type='primary') and teks.strip():
        h = prediksi(teks, model, pp)
        st.markdown(f'**Setelah preprocessing:** `{h["bersih"] or "(kosong)"}`')
        if h['cluster'] == -1:
            st.warning('Tidak ada kata yang dikenali model. Coba tulis ulasan yang lebih spesifik.')
        else:
            if not pp.cukup_panjang(h['bersih']):
                st.info(f'Ulasan ini hanya punya {len(h["bersih"].split())} token setelah preprocessing '
                        f'(data latih minimal {pp.min_token}), jadi hasilnya kurang andal.')
            st.success(f'Cluster {h["cluster"]}: **{h["nama"]}**')
            st.caption('Kata kunci cluster: ' + ', '.join(KATA[h['cluster']][:8]))
            skor = pd.DataFrame({'Cluster': [f'{c}: {NAMA[c]}' for c in range(len(h['jarak']))],
                                 'Jarak ke centroid': h['jarak']}).set_index('Cluster')
            st.bar_chart(skor, horizontal=True)
            st.caption('Jarak ulasan ke pusat (centroid) tiap cluster di ruang LSA. '
                       'Cluster dengan jarak terkecil menjadi hasil prediksi.')

# --- Tab 2: file CSV ----------------------------------------------------------
with tab_banyak:
    st.write('Unggah CSV yang memiliki kolom teks ulasan. Setiap baris akan diprediksi clusternya.')
    berkas = st.file_uploader('File CSV', type='csv')
    if berkas is not None:
        df_in = pd.read_csv(berkas)
        kolom = st.selectbox('Kolom teks ulasan', df_in.columns,
                             index=list(df_in.columns).index('original_text') if 'original_text' in df_in else 0)
        if st.button('Prediksi semua', type='primary'):
            with st.spinner(f'Memproses {len(df_in):,} ulasan...'):
                hasil = [prediksi(t, model, pp) for t in df_in[kolom].astype(str)]
            df_out = df_in.assign(teks_bersih=[h['bersih'] for h in hasil],
                                  cluster=[h['cluster'] for h in hasil],
                                  nama_cluster=[h['nama'] for h in hasil])
            st.bar_chart(df_out['nama_cluster'].value_counts(), horizontal=True)
            st.dataframe(df_out[[kolom, 'teks_bersih', 'nama_cluster']], width='stretch')
            st.download_button('Unduh hasil (CSV)', df_out.to_csv(index=False).encode('utf-8'),
                               'hasil_prediksi_cluster.csv', 'text/csv')

# --- Tab 3: jelajahi cluster ------------------------------------------------
with tab_jelajah:
    tampil = ringkasan.rename(columns={'nama_cluster': 'Cluster', 'jumlah': 'Jumlah ulasan',
                                       'rating_rata2': 'Rating rata-rata',
                                       'persen_rating_1_2': 'Rating 1–2 (%)'})
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader('Jumlah ulasan per cluster')
        st.bar_chart(tampil.set_index('Cluster')['Jumlah ulasan'], horizontal=True)
    with kanan:
        st.subheader('Rata-rata rating per cluster')
        st.bar_chart(tampil.set_index('Cluster')['Rating rata-rata'], horizontal=True)
    st.dataframe(tampil[['cluster', 'Cluster', 'Jumlah ulasan', 'Rating rata-rata', 'Rating 1–2 (%)']].round(2),
                 hide_index=True, width='stretch')

    st.divider()
    c = st.selectbox('Pilih cluster', list(NAMA), format_func=lambda c: f'{c}: {NAMA[c]}')
    st.markdown('**Kata kunci:** ' + ', '.join(KATA[c]))
    anggota = ulasan[ulasan['cluster'] == c]
    col1, col2, col3 = st.columns(3)
    col1.metric('Jumlah ulasan', f'{len(anggota):,}')
    col2.metric('Rating rata-rata', f"{anggota['score'].mean():.2f}")
    col3.metric('Rating 1–2', f"{100 * (anggota['score'] <= 2).mean():.0f}%")
    cari = st.text_input('Cari kata di ulasan cluster ini (opsional)')
    if cari:
        anggota = anggota[anggota['original_text'].str.contains(cari, case=False, regex=False)]
    st.dataframe(anggota[['score', 'original_text']].sample(min(20, len(anggota)), random_state=0)
                 if len(anggota) else anggota[['score', 'original_text']],
                 hide_index=True, width='stretch')
    st.caption('Menampilkan maksimal 20 ulasan acak.')

# --- Tab 4: evaluasi model --------------------------------------------------
with tab_model:
    st.subheader('Pemilihan jumlah cluster (k)')
    st.line_chart(evaluasi['k'][['Silhouette', 'Coherence NPMI', 'Stabilitas (ARI)']])
    st.dataframe(evaluasi['k'].round(3), width='stretch')
    st.caption('k dipilih sebagai k terkecil ≥ 3 dengan cluster terbesar ≤ 40% dokumen.')
    st.subheader('Perbandingan algoritma')
    st.dataframe(evaluasi['algoritma'].round(3), width='stretch')
    st.subheader('Perbandingan skenario representasi & preprocessing')
    st.dataframe(evaluasi['skenario'].round(3), width='stretch')
    st.subheader('Analisis tambahan: cluster vs Aspect bawaan dataset (%)')
    st.dataframe(evaluasi['aspect'].round(1), width='stretch')
    st.caption('Aspect tidak dipakai saat clustering; hanya pembanding setelahnya.')
