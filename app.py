"""ROBLOX REVIEW INTELLIGENCE — dashboard Streamlit Final Project Text Mining (Kelompok 9).

Tema: UI game "simulator" — panel cyan bergaris tepi navy tebal, header pink, tombol hijau/oranye
yang timbul, teks putih bergaris tepi, dan bar progres. Semua ikon digambar dengan SVG di file ini.

Navigasi (tab): 01 Overview · 02 Cluster Insights · 03 Prediction Lab · 04 Evaluation.

Jalankan:  streamlit run app.py
"""
from html import escape
from pathlib import Path
from string import Template
import textwrap
import base64

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import Normalizer

from preprocessing import Preprocessor

BASE = Path(__file__).parent
MODEL_DIR = BASE / 'model'
DATA_DIR = BASE / 'data'
ASSET_DIR = BASE / 'assets'

# ===========================================================================
# FONT — ganti font cukup di sini (nama harus persis seperti di fonts.google.com)
# ===========================================================================
FONT_JUDUL = 'Luckiest Guy'     # judul besar bergaya kartun
FONT_TEKS = 'Fredoka'           # teks, tombol, angka (bulat & tebal seperti UI game)
# Ketebalan yang diminta dari Google Fonts. 'Luckiest Guy' hanya punya ketebalan 400.
BOBOT = {FONT_JUDUL: '400', FONT_TEKS: '400;500;600;700'}


def url_google_font(nama, bobot):
    return f"https://fonts.googleapis.com/css2?family={nama.replace(' ', '+')}:wght@{bobot}&display=swap"


IMPORT_FONT = '\n'.join(f"@import url('{url_google_font(f, BOBOT[f])}');" for f in dict.fromkeys(BOBOT))
CSS_JUDUL = f"'{FONT_JUDUL}', '{FONT_TEKS}', sans-serif"
CSS_TEKS = f"'{FONT_TEKS}', 'Segoe UI', Helvetica, Arial, sans-serif"

# ===========================================================================
# WARNA — palet UI game simulator
# ===========================================================================
NAVY = '#1B2A4A'          # garis tepi tebal & bayangan
CYAN, CYAN_TUA = '#3CC8F0', '#1FA6D6'
PANEL_DALAM = '#E8F7FF'   # isi panel (kartu putih kebiruan)
PINK, PINK_TUA = '#F2507B', '#C9305C'
HIJAU, HIJAU_TUA = '#5BD13A', '#3A9C22'
ORANYE, ORANYE_TUA = '#FFA41B', '#D9800A'
KUNING, UNGU, MERAH, BIRU = '#FFD23F', '#B455F5', '#F2455A', '#2F9BFF'
TEKS = '#1B2A4A'
AKSEN_CLUSTER = ['#4CD964', '#FFB020', '#FF5C8A', '#3DA5FF', '#B455F5', '#FF7A3D']
RIBU_LABEL = "replace(format(datum.value, ','), /,/g, '.')"   # 1,000 -> 1.000
# Label panjang dipecah jadi beberapa baris (pemisah '|') agar muat di desktop maupun HP
LABEL_BARIS = "split(datum.label, '|')"


def bungkus(teks, lebar=24):
    return '|'.join(textwrap.wrap(str(teks), lebar))

st.set_page_config(page_title='Roblox Review Intelligence', page_icon='🎮', layout='wide',
                   initial_sidebar_state='collapsed')


# ===========================================================================
# 1. MODEL & DATA  (logika sama dengan versi sebelumnya; di-cache agar dimuat sekali)
# ===========================================================================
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


@st.cache_data
def ulasan_wakil(_model, teks_bersih, labels, n_token, n=3):
    """Ulasan terdekat ke centroid tiap cluster, prioritas >= 5 token (sama dengan notebook 6.5)."""
    X = _model['vectorizer'].transform(teks_bersih)
    Z = Normalizer().fit_transform(_model['svd'].transform(X))
    hasil = {}
    for c in sorted(set(labels) - {-1}):
        idx = np.where(labels == c)[0]
        jarak = ((Z[idx] - _model['centroid_asli'][c]) ** 2).sum(axis=1)
        urut = idx[np.argsort(jarak)]
        panjang = urut[n_token[urut] >= 5]
        hasil[c] = list((panjang if len(panjang) >= n else urut)[:n])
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
K = model['k']
LABELS = ulasan['cluster'].to_numpy()
KATA = kata_kunci_cluster(model, ulasan['text_with_stemming'], LABELS)
WAKIL = ulasan_wakil(model, ulasan['text_with_stemming'], LABELS, ulasan['n_token'].to_numpy())
N_VALID = int((LABELS >= 0).sum())
n_komponen = int(model['svd'].n_components)
n_fitur = len(model['vectorizer'].vocabulary_)
n_algo, n_sken = len(evaluasi['algoritma']), len(evaluasi['skenario'])

# Interpretasi singkat: disusun dari kata kunci, ulasan wakil, dan cek klaim di notebook (6.5 & 6.8).
# Kunci = nama cluster di model; jika nama diubah di notebook, perbarui juga di sini.
INTERPRETASI = {
    'Item hilang & Robux tidak dikembalikan':
        'Keluhan item (terutama item avatar) yang dihapus atau hilang, disertai tuntutan agar Robux '
        'dikembalikan sesuai harga beli. Cluster paling negatif.',
    'Bug & permintaan perbaikan':
        'Laporan bug pada kontrol, layar, kamera, atau fitur dalam game, disertai permintaan agar '
        'segera diperbaiki.',
    'Lag & performa':
        'Keluhan lag dan performa yang dikaitkan dengan jaringan atau perangkat. Sebagian kecil justru '
        'memuji game yang "tidak lag".',
    'Pujian: seru & mabar':
        'Ulasan positif tentang keseruan bermain, banyaknya pilihan game, dan bermain bersama teman (mabar).',
    'Pujian: bagus & banyak map':
        'Ulasan positif yang umumnya singkat, menilai game bagus dan memiliki banyak map.',
    'Campuran: akun, login, update & lainnya':
        'Cluster campuran dengan topik beragam: akun, login, update, serta komentar umum lain. '
        'Batas topiknya paling kabur.',
}
IKON_NAMA = {
    'Item hilang & Robux tidak dikembalikan': 'koin', 'Bug & permintaan perbaikan': 'kumbang',
    'Lag & performa': 'petir', 'Pujian: seru & mabar': 'bintang',
    'Pujian: bagus & banyak map': 'hati', 'Campuran: akun, login, update & lainnya': 'chat',
}


# ===========================================================================
# 2. IKON SVG (gaya kartun: warna cerah + garis tepi navy)
# ===========================================================================
S = f'stroke="{NAVY}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'
IKON = {
    'koin': f'<circle cx="12" cy="12" r="9.5" fill="{KUNING}" {S}/><circle cx="12" cy="12" r="6" fill="#FFE27A" {S}/>'
            f'<path d="M12 8.5v7" {S}/>',
    'kumbang': f'<ellipse cx="12" cy="14" rx="6" ry="7" fill="{HIJAU}" {S}/><circle cx="12" cy="6.5" r="3" fill="{HIJAU_TUA}" {S}/>'
               f'<path d="M12 8v13M6 11 3 9M6 15H2.5M6.5 19 4 21.5M18 11l3-2M18 15h3.5M17.5 19l2.5 2.5" {S}/>',
    'petir': f'<path d="M13.5 2 4.5 13.5h6L9 22l10-12.5h-6.5z" fill="{KUNING}" {S}/>',
    'bintang': f'<path d="m12 2.5 2.9 6 6.6.8-4.9 4.6 1.3 6.6L12 17.3 6.1 20.5l1.3-6.6L2.5 9.3l6.6-.8z" fill="{KUNING}" {S}/>',
    'hati': f'<path d="M12 20.5S3 15 3 8.8A4.6 4.6 0 0 1 12 6.6a4.6 4.6 0 0 1 9 2.2C21 15 12 20.5 12 20.5z" fill="{MERAH}" {S}/>'
            f'<path d="M7.2 8.2a2 2 0 0 1 2-1.6" stroke="#fff" stroke-width="2" stroke-linecap="round" fill="none"/>',
    'chat': f'<path d="M4 4h16a1.5 1.5 0 0 1 1.5 1.5v10A1.5 1.5 0 0 1 20 17H10l-5 4v-4H4a1.5 1.5 0 0 1-1.5-1.5v-10A1.5 1.5 0 0 1 4 4z" fill="{BIRU}" {S}/>'
            f'<circle cx="8" cy="10.5" r="1.3" fill="#fff"/><circle cx="12" cy="10.5" r="1.3" fill="#fff"/><circle cx="16" cy="10.5" r="1.3" fill="#fff"/>',
    'dokumen': f'<path d="M6 2.5h8l4.5 4.5v14.5H6z" fill="#fff" {S}/><path d="M14 2.5V7h4.5M9 12h6M9 16h6" {S}/>',
    'grid': f'<rect x="3" y="3" width="8" height="8" rx="2" fill="{PINK}" {S}/><rect x="13" y="3" width="8" height="8" rx="2" fill="{KUNING}" {S}/>'
            f'<rect x="3" y="13" width="8" height="8" rx="2" fill="{BIRU}" {S}/><rect x="13" y="13" width="8" height="8" rx="2" fill="{HIJAU}" {S}/>',
    'lapisan': f'<path d="M12 3 2.5 8 12 13l9.5-5z" fill="{UNGU}" {S}/><path d="m2.5 12.5 9.5 5 9.5-5" fill="none" {S}/>'
               f'<path d="m2.5 16.5 9.5 5 9.5-5" fill="none" {S}/>',
    'tabung': f'<path d="M9 2.5h6M10 2.5V9l-5.5 10a1.7 1.7 0 0 0 1.5 2.5h12a1.7 1.7 0 0 0 1.5-2.5L14 9V2.5" fill="#fff" {S}/>'
              f'<path d="M6.8 15h10.4l1.8 4a1 1 0 0 1-.9 1.5H6a1 1 0 0 1-.9-1.5z" fill="{HIJAU}"/>',
    'panah': f'<path d="M3 9h10V4.5l8 7.5-8 7.5V15H3z" fill="#fff" {S}/>',
    'trofi': f'<path d="M7 3h10v5a5 5 0 0 1-10 0z" fill="{KUNING}" {S}/><path d="M7 5H4v2a3 3 0 0 0 3 3M17 5h3v2a3 3 0 0 1-3 3" fill="none" {S}/>'
             f'<path d="M12 13v4M8 21h8l-1-4H9z" fill="{ORANYE}" {S}/>',
}


def ikon(nama, ukuran=28):
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" '
            f'style="flex-shrink:0">{IKON[nama]}</svg>')


def gambar_hero():
    """Jika ada assets/hero.jpg|png (mis. ilustrasi milik kelompok), pakai sebagai latar halaman."""
    for nama in ['hero.jpg', 'hero.jpeg', 'hero.png', 'hero.webp']:
        p = ASSET_DIR / nama
        if p.exists():
            mime = 'png' if p.suffix == '.png' else ('webp' if p.suffix == '.webp' else 'jpeg')
            return f"url('data:image/{mime};base64,{base64.b64encode(p.read_bytes()).decode()}')"
    return None


# Latar: "dunia game" yang diburamkan. Default berupa gumpalan warna cerah; bisa diganti assets/hero.jpg.
_gambar = gambar_hero()
LATAR_HALAMAN = (f"linear-gradient(rgba(120,200,255,.35), rgba(120,220,120,.35)), {_gambar} center/cover fixed"
                 if _gambar else
                 "radial-gradient(circle at 12% 18%, #FFD86B 0, transparent 22%),"
                 "radial-gradient(circle at 88% 12%, #FF9F68 0, transparent 20%),"
                 "radial-gradient(circle at 78% 70%, #7BE36B 0, transparent 28%),"
                 "radial-gradient(circle at 20% 82%, #FF8FB1 0, transparent 22%),"
                 "radial-gradient(circle at 50% 45%, #9BE7FF 0, transparent 40%),"
                 "linear-gradient(180deg, #8FDBFF 0%, #A6EB8C 70%, #7ED36A 100%)")


# ===========================================================================
# 3. GAYA VISUAL (CSS)
#    CSS ditulis di string BIASA (bukan f-string), jadi kurung kurawal CSS ditulis normal { }.
#    Nilai dari Python dimasukkan lewat placeholder $nama (string.Template).
# ===========================================================================
CSS = Template("""
<style>
$import_font

html, body, .stMarkdown, p, label, input, textarea, button, [data-testid="stWidgetLabel"] { font-family: $teks; }
:where([data-testid="stMarkdownContainer"]) :where(div, span) { font-family: $teks; }
[data-testid="stIconMaterial"], [class*="material-symbols"] { font-family: 'Material Symbols Rounded' !important; }
[data-testid="stAppViewContainer"] { background: $latar_halaman; background-attachment: fixed; }
[data-testid="stAppViewContainer"]::before { content: ''; position: fixed; inset: 0; pointer-events: none;
  backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a { display: none !important; }
.block-container { max-width: 1200px; padding-top: 1rem; padding-bottom: 2rem; position: relative; z-index: 1; }
[data-testid="stMarkdownContainer"] :is(h1, h2, h3), [data-testid="stMarkdownContainer"] :is(h1, h2, h3) * { font-family: $judul !important; }

/* ---------- TEKS BERGARIS TEPI (khas UI game) ---------- */
.outline { color: #fff; text-shadow: 2px 0 0 $navy, -2px 0 0 $navy, 0 2px 0 $navy, 0 -2px 0 $navy,
  1.5px 1.5px 0 $navy, -1.5px 1.5px 0 $navy, 1.5px -1.5px 0 $navy, -1.5px -1.5px 0 $navy, 0 4px 0 $navy; }
.outline-tipis { color: #fff; text-shadow: 1.5px 0 0 $navy, -1.5px 0 0 $navy, 0 1.5px 0 $navy, 0 -1.5px 0 $navy,
  1px 1px 0 $navy, -1px 1px 0 $navy, 1px -1px 0 $navy, -1px -1px 0 $navy; }

/* ---------- PANEL (jendela game) ---------- */
.panel, [class*="st-key-panel"] { background: $cyan; border: 4px solid $navy; border-radius: 22px;
  box-shadow: 0 6px 0 $navy, 0 14px 28px rgba(27, 42, 74, .22); }
.panel { padding: 18px; }
[class*="st-key-panel"] { padding: 16px 18px 18px !important; gap: 12px; }
.ptitle { display: inline-flex; align-items: center; gap: 10px; font-family: $judul; font-size: 1.7rem; line-height: 1;
  letter-spacing: .02em; margin: 2px 0 4px; }
.ptitle-pink { display: flex; align-items: center; gap: 12px; background: $pink; border: 4px solid $navy; border-radius: 16px;
  padding: 8px 16px; margin: -4px -4px 14px; box-shadow: inset 0 -5px 0 $pink_tua; }
.inner { background: $panel_dalam; border: 3px solid $navy; border-radius: 16px; padding: 14px 16px; }
.inner-putih { background: #fff; }
.note { color: $navy; font-size: .95rem; line-height: 1.5; font-weight: 500; }
.note-panel { background: rgba(255,255,255,.55); border-radius: 12px; padding: 8px 12px; }

/* ---------- TOP BAR ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.brand { display: flex; align-items: center; gap: 12px; }
.brand-logo { width: 54px; height: 54px; border-radius: 16px; background: $pink; border: 4px solid $navy;
  display: grid; place-items: center; box-shadow: 0 4px 0 $navy; }
.brand-nama { font-family: $judul; font-size: 1.7rem; line-height: 1; }
.brand-sub { font-weight: 700; color: $navy; font-size: .85rem; margin-top: 4px; }
.tombol { display: inline-flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1rem; padding: 9px 18px;
  border: 3px solid $navy; border-radius: 14px; box-shadow: inset 0 -5px 0 rgba(0,0,0,.18), 0 4px 0 $navy; }
.t-hijau { background: $hijau; } .t-oranye { background: $oranye; } .t-pink { background: $pink; }
.t-ungu { background: $ungu; } .t-biru { background: $biru; } .t-merah { background: $merah; }

/* ---------- TAB = TOMBOL MENU GAME ---------- */
[data-testid="stTabs"] [role="tablist"] { gap: 10px; flex-wrap: wrap; border: none !important; box-shadow: none !important;
  margin: 18px 0 6px; overflow: visible; }
[data-testid="stTab"] > div:not([data-testid]) { display: none !important; }
[data-testid="stTab"] { border: 3px solid $navy; border-radius: 16px; padding: 9px 20px; cursor: pointer; opacity: .88;
  box-shadow: inset 0 -5px 0 rgba(0,0,0,.18), 0 4px 0 $navy; transition: transform .1s, opacity .1s; }
[data-testid="stTab"]:nth-child(1) { background: $ungu; }
[data-testid="stTab"]:nth-child(2) { background: $merah; }
[data-testid="stTab"]:nth-child(3) { background: $biru; }
[data-testid="stTab"]:nth-child(4) { background: $oranye; }
[data-testid="stTab"] p { font-family: $teks; font-weight: 700; font-size: 1.05rem; color: #fff !important;
  text-shadow: 1.5px 0 0 $navy, -1.5px 0 0 $navy, 0 1.5px 0 $navy, 0 -1.5px 0 $navy, 1px 1px 0 $navy, -1px -1px 0 $navy, 1px -1px 0 $navy, -1px 1px 0 $navy; }
[data-testid="stTab"]:hover { opacity: 1; transform: translateY(-2px); }
[data-testid="stTab"][aria-selected="true"] { opacity: 1; transform: translateY(-3px); outline: 4px solid $kuning; outline-offset: 2px; }

/* ---------- HERO ---------- */
.hero { display: grid; grid-template-columns: 1.15fr 1fr; gap: 22px; align-items: stretch; }
.hero h1 { color: #fff !important; font-size: clamp(2.6rem, 5.6vw, 4.3rem); line-height: .95; margin: 6px 0 12px; padding: 0; letter-spacing: .02em; }
.hero h1 .kuning { color: $kuning; }
.hero-sub { font-weight: 700; font-size: 1.15rem; margin-bottom: 10px; }
.hero-desc { color: $navy; font-weight: 500; line-height: 1.55; }
.chips-tombol { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
.chips-tombol .tombol { font-size: .9rem; padding: 6px 14px; }
.konversi { display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; align-items: center; margin-bottom: 10px; }
.slot { background: $cyan_tua; border: 3px solid $navy; border-radius: 14px; padding: 8px 12px; display: flex; align-items: center;
  gap: 10px; box-shadow: inset 0 -4px 0 rgba(0,0,0,.15); min-width: 0; }
.slot b { font-size: 1.45rem; line-height: 1; }
.slot span { display: block; font-size: .76rem; font-weight: 600; color: $navy; }
.bar { position: relative; height: 34px; background: $navy; border: 3px solid $navy; border-radius: 12px; overflow: hidden; }
.bar > i { position: absolute; inset: 0 auto 0 0; background: linear-gradient(180deg, #7BEA5A, $hijau 55%, $hijau_tua);
  border-radius: 9px; }
.bar > span { position: relative; z-index: 1; display: grid; place-items: center; height: 100%; font-weight: 700; font-size: 1rem; }
.bar-kecil { height: 24px; border-radius: 10px; }
.bar-kecil > span { font-size: .8rem; }
.bar-kuning > i { background: linear-gradient(180deg, #FFE27A, $kuning 55%, #E0A800); }
.slogan { text-align: center; font-weight: 700; color: #FFF36B; margin-top: 8px; font-size: 1rem; }

/* ---------- STATS (seperti panel "Stats!") ---------- */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
.stat-row { display: flex; align-items: center; gap: 12px; background: #fff; border: 3px solid $navy; border-radius: 14px;
  padding: 10px 14px; box-shadow: inset 0 -4px 0 #D5ECF8; }
.stat-row .lab { flex: 1; font-weight: 700; color: $navy; line-height: 1.2; }
.stat-row .lab small { display: block; font-weight: 500; font-size: .76rem; opacity: .75; }
.stat-row .val { font-weight: 700; font-size: 1.45rem; color: $navy; }

/* ---------- KARTU CLUSTER ---------- */
.cgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 20px; }
.ccard { background: $cyan; border: 4px solid $navy; border-radius: 22px; padding: 14px; box-shadow: 0 6px 0 $navy; }
.chead { display: flex; align-items: center; gap: 12px; background: var(--acc); border: 3px solid $navy; border-radius: 16px;
  padding: 8px 12px; box-shadow: inset 0 -5px 0 rgba(0,0,0,.16); margin-bottom: 12px; }
.chead .ik { width: 48px; height: 48px; background: #fff; border: 3px solid $navy; border-radius: 14px; display: grid; place-items: center; }
.chead .no { font-weight: 700; font-size: .8rem; }
.chead .nm { font-weight: 700; font-size: 1.15rem; line-height: 1.15; }
.barlab { display: flex; justify-content: space-between; font-weight: 700; font-size: .8rem; color: $navy; margin: 8px 0 4px; }
.cinterp { color: $navy; font-size: .92rem; line-height: 1.5; font-weight: 500; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font-weight: 600; font-size: .8rem; color: $navy; background: #fff; border: 2px solid $navy; border-radius: 999px; padding: 2px 10px; }
.mini-lab { font-weight: 700; font-size: .78rem; letter-spacing: .06em; color: $navy; margin: 12px 0 6px; text-transform: uppercase; }
.quote { font-size: .86rem; color: $navy; background: #fff; border: 2px solid $navy; border-radius: 14px 14px 14px 4px;
  padding: 7px 11px; margin: 7px 0; line-height: 1.45; }

/* ---------- HASIL PREDIKSI (seperti jendela popup) ---------- */
.popup { background: $cyan; border: 4px solid $navy; border-radius: 22px; padding: 14px 16px 16px; box-shadow: 0 6px 0 $navy; }
.hasil-nama { font-family: $judul; font-size: 2rem; line-height: 1.05; letter-spacing: .02em; margin: 4px 0 2px; }
.mono { font-weight: 600; font-size: .95rem; color: $navy; background: #fff; border: 3px solid $navy; border-radius: 12px; padding: 8px 12px; word-break: break-word; }
.warn { font-weight: 700; color: $navy; background: $kuning; border: 3px solid $navy; border-radius: 12px; padding: 8px 12px; font-size: .88rem; margin-top: 10px; }
.placeholder { background: rgba(255,255,255,.6); border: 4px dashed $navy; border-radius: 22px; padding: 40px 22px; text-align: center;
  color: $navy; font-weight: 600; }

/* ---------- PANDUAN METRIK ---------- */
.mgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
.mcard { background: #fff; border: 3px solid $navy; border-radius: 16px; padding: 12px 14px; box-shadow: inset 0 -4px 0 #D5ECF8; }
.mcard b { color: $navy; font-size: 1.05rem; }
.mcard .dir { display: inline-block; margin: 6px 0 2px; font-weight: 700; font-size: .72rem; color: #fff; background: $hijau;
  border: 2px solid $navy; border-radius: 8px; padding: 1px 8px; }
.mcard p { color: $navy; font-size: .84rem; margin: 4px 0 0; line-height: 1.4; }

/* ---------- FOOTER ---------- */
.footer { display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: 14px; margin-top: 40px; }
.footer .inner div { color: $navy; font-size: .9rem; line-height: 1.55; font-weight: 500; }
.footer a { color: $pink_tua; font-weight: 700; text-decoration: none; }

/* ---------- WIDGET STREAMLIT ---------- */
.stButton > button, .stDownloadButton > button { border: 3px solid $navy !important; border-radius: 14px; font-weight: 700;
  font-size: 1.05rem; color: #fff !important; background: $oranye; box-shadow: inset 0 -5px 0 rgba(0,0,0,.18), 0 4px 0 $navy; }
.stButton > button p, .stDownloadButton > button p { font-weight: 700; color: #fff;
  text-shadow: 1.5px 0 0 $navy, -1.5px 0 0 $navy, 0 1.5px 0 $navy, 0 -1.5px 0 $navy, 1px 1px 0 $navy, -1px -1px 0 $navy; }
.stButton > button[kind="primary"] { background: $hijau; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); filter: brightness(1.06); }
.stButton > button:active { transform: translateY(2px); box-shadow: inset 0 -2px 0 rgba(0,0,0,.18), 0 1px 0 $navy; }
[data-testid="stWidgetLabel"] p { font-weight: 700; color: $navy; }
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input { background: #fff; color: $navy; font-weight: 500; }
[data-testid="stTextArea"] > div > div, [data-testid="stTextInput"] > div > div, [data-baseweb="select"] > div {
  border: 3px solid $navy !important; border-radius: 14px !important; background: #fff !important; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 3px dashed $navy; border-radius: 16px; }
[data-testid="stDataFrame"] { border: 3px solid $navy; border-radius: 14px; overflow: hidden; background: #fff; }
[data-testid="stExpander"] details { background: #fff; border: 3px solid $navy !important; border-radius: 14px; }
[data-testid="stExpander"] summary p { font-weight: 700; color: $navy; }
/* kotak putih pembungkus grafik (container ber-key 'grafik_...') */
[class*="st-key-grafik"] { overflow-x: auto; background: #fff; border: 3px solid $navy; border-radius: 16px; padding: 10px 12px 6px !important;
  box-shadow: inset 0 -4px 0 #D5ECF8; }
[data-testid="stCaptionContainer"] p { color: $navy !important; font-weight: 600; }

@media (max-width: 900px) {
  .hero { grid-template-columns: 1fr; }
  .footer { grid-template-columns: 1fr; }
  .konversi { grid-template-columns: 1fr auto 1fr; }
}
</style>
""").substitute(import_font=IMPORT_FONT, judul=CSS_JUDUL, teks=CSS_TEKS, latar_halaman=LATAR_HALAMAN, navy=NAVY,
                cyan=CYAN, cyan_tua=CYAN_TUA, panel_dalam=PANEL_DALAM, pink=PINK, pink_tua=PINK_TUA, hijau=HIJAU,
                hijau_tua=HIJAU_TUA, oranye=ORANYE, kuning=KUNING, ungu=UNGU, merah=MERAH, biru=BIRU)
st.markdown(CSS, unsafe_allow_html=True)


def tema_altair():
    huruf = CSS_TEKS.replace("'", '')
    return {'config': {
        'background': '#FFFFFF', 'view': {'stroke': 'transparent'}, 'font': huruf,
        'axis': {'labelColor': NAVY, 'titleColor': NAVY, 'gridColor': '#E3F1FA', 'domainColor': NAVY,
                 'tickColor': NAVY, 'labelFontSize': 12, 'titleFontSize': 13, 'labelFontWeight': 600,
                 'titleFontWeight': 700, 'labelFont': huruf, 'titleFont': huruf},
        'legend': {'labelColor': NAVY, 'titleColor': NAVY, 'labelFontSize': 12},
        'header': {'labelColor': NAVY, 'labelFontSize': 14, 'labelFont': huruf, 'labelFontWeight': 700, 'title': None},
        'title': {'color': NAVY, 'font': huruf, 'fontSize': 14, 'anchor': 'start'},
    }}


alt.theme.register('game_ui', enable=True)(tema_altair)


def html(potongan):
    """Render HTML. Indentasi tiap baris dibuang dulu, karena di Markdown baris yang diawali
    4+ spasi dianggap blok kode (HTML akan tampil sebagai teks mentah)."""
    st.markdown('\n'.join(baris.strip() for baris in potongan.splitlines()), unsafe_allow_html=True)


_nomor_grafik = [0]


def grafik(chart, width='stretch'):
    """Tampilkan grafik Altair di dalam kotak putih bergaris tepi navy."""
    _nomor_grafik[0] += 1
    with st.container(key=f'grafik_{_nomor_grafik[0]}'):
        st.altair_chart(chart, width=width)


def ribu(n):
    """Format ribuan ala Indonesia: 7364 -> 7.364"""
    return f'{int(n):,}'.replace(',', '.')


def judul_panel(teks, nama_ikon=None):
    """Judul panel: teks putih bergaris tepi navy (seperti 'Stats!' / 'Pets!' di UI game)."""
    ik = ikon(nama_ikon, 34) if nama_ikon else ''
    html(f'<div class="ptitle outline">{ik}{teks}</div>')


def bar(persen, teks, kecil=False, warna=''):
    persen = max(0.0, min(100.0, float(persen)))
    kelas = 'bar' + (' bar-kecil' if kecil else '') + (f' bar-{warna}' if warna else '')
    return f'<div class="{kelas}"><i style="width:{persen:.1f}%"></i><span class="outline-tipis">{teks}</span></div>'


# ===========================================================================
# 4. TOP BAR + NAVIGASI
# ===========================================================================
html(f"""
<div class="topbar">
  <div class="brand"><div class="brand-logo">{ikon('grid', 30)}</div>
    <div><div class="brand-nama outline">Roblox Review Intelligence</div>
    <div class="brand-sub">Final Project Text Mining · Sains Data ITS</div></div></div>
  <span class="tombol t-pink outline-tipis">{ikon('trofi', 22)} Kelompok 9</span>
</div>""")

tab_overview, tab_clusters, tab_prediction, tab_evaluation = st.tabs([
    '01  Overview', '02  Cluster Insights', '03  Prediction Lab', '04  Evaluation'])

dist = ringkasan[['cluster', 'nama_cluster', 'jumlah', 'rating_rata2', 'persen_rating_1_2']].copy()
dist['persen'] = 100 * dist['jumlah'] / dist['jumlah'].sum()
dist['label'] = (dist['cluster'].astype(str) + ' · ' + dist['nama_cluster']).map(bungkus)
dist['kode'] = 'C' + dist['cluster'].astype(str)
dist['teks'] = dist.apply(lambda r: f"{ribu(r.jumlah)}  ({r.persen:.1f}%)", axis=1)
urutan = dist.sort_values('jumlah', ascending=False)['label'].tolist()
urutan_kode = dist.sort_values('jumlah', ascending=False)['kode'].tolist()
SKALA_CLUSTER = alt.Scale(domain=list(range(K)), range=AKSEN_CLUSTER)


# ===========================================================================
# TAB 1 — OVERVIEW
# ===========================================================================
with tab_overview:
    html(f"""
    <div class="hero">
      <div class="panel">
        <div class="ptitle-pink"><span class="ptitle outline" style="margin:0">Roblox Review Intelligence</span></div>
        <h1 class="outline">READ. CLUSTER.<br><span class="kuning">UNDERSTAND!</span></h1>
        <div class="hero-sub outline-tipis">Understanding Player Experience Through Unsupervised Learning</div>
        <div class="hero-desc">Ribuan ulasan pemain Roblox di Google Play dikelompokkan berdasarkan kemiripan isi,
        tanpa label, untuk menemukan topik pengalaman pemain: dari keluhan Robux dan bug hingga keseruan
        bermain bersama teman.</div>
        <div class="chips-tombol">
          <span class="tombol t-ungu outline-tipis">TEXT MINING</span><span class="tombol t-biru outline-tipis">TF-IDF</span>
          <span class="tombol t-merah outline-tipis">LSA</span><span class="tombol t-hijau outline-tipis">K-MEANS</span></div>
      </div>
      <div class="panel">
        <div class="ptitle-pink">{ikon('lapisan', 30)}<span class="ptitle outline" style="margin:0">Alur Model</span></div>
        <div class="konversi">
          <div class="slot">{ikon('dokumen', 30)}<div><b class="outline-tipis">{ribu(len(ulasan))}</b><span>ulasan bersih</span></div></div>
          {ikon('panah', 34)}
          <div class="slot">{ikon('tabung', 30)}<div><b class="outline-tipis">{ribu(n_fitur)}</b><span>fitur TF-IDF</span></div></div>
        </div>
        <div class="konversi">
          <div class="slot">{ikon('tabung', 30)}<div><b class="outline-tipis">{ribu(n_fitur)}</b><span>fitur TF-IDF</span></div></div>
          {ikon('panah', 34)}
          <div class="slot">{ikon('lapisan', 30)}<div><b class="outline-tipis">{n_komponen}</b><span>komponen LSA</span></div></div>
        </div>
        <div class="konversi">
          <div class="slot">{ikon('lapisan', 30)}<div><b class="outline-tipis">{n_komponen}</b><span>komponen LSA</span></div></div>
          {ikon('panah', 34)}
          <div class="slot">{ikon('grid', 30)}<div><b class="outline-tipis">{K}</b><span>cluster {escape(model['algoritma'])}</span></div></div>
        </div>
        {bar(100 * N_VALID / len(ulasan), f'{ribu(N_VALID)} / {ribu(len(ulasan))} ulasan terklaster')}
        <div class="slogan outline-tipis">Tanpa label, murni dari kemiripan isi!</div>
      </div>
    </div>""")

    html('<div style="height:26px"></div>')
    with st.container(key='panel_stats'):
        judul_panel('Stats!', 'trofi')
        html(f"""
        <div class="stats">
          <div class="stat-row">{ikon('dokumen', 34)}<div class="lab">Ulasan<small>setelah preprocessing</small></div><div class="val">{ribu(len(ulasan))}</div></div>
          <div class="stat-row">{ikon('grid', 34)}<div class="lab">Cluster<small>{escape(model['algoritma'])}</small></div><div class="val">{K}</div></div>
          <div class="stat-row">{ikon('lapisan', 34)}<div class="lab">Komponen LSA<small>Truncated SVD + L2</small></div><div class="val">{n_komponen}</div></div>
          <div class="stat-row">{ikon('tabung', 34)}<div class="lab">Diuji<small>algoritma + skenario</small></div><div class="val">{n_algo} + {n_sken}</div></div>
        </div>""")

    html('<div style="height:26px"></div>')
    with st.container(key='panel_distribusi'):
        judul_panel('Distribusi Cluster!', 'grid')
        kiri, kanan = st.columns([1.65, 1], gap='medium')
        with kiri:
            dasar = alt.Chart(dist).encode(
                y=alt.Y('label:N', sort=urutan, title=None, axis=alt.Axis(labelExpr=LABEL_BARIS, labelLimit=240, labelFontSize=13, labelPadding=10,
                                                                          ticks=False, domain=False)),
                x=alt.X('jumlah:Q', title='Jumlah ulasan', axis=alt.Axis(grid=True, tickCount=5, labelExpr=RIBU_LABEL),
                        scale=alt.Scale(domain=[0, dist['jumlah'].max() * 1.45])))
            batang = dasar.mark_bar(cornerRadius=8, height=26, stroke=NAVY, strokeWidth=2.5).encode(
                color=alt.Color('cluster:N', scale=SKALA_CLUSTER, legend=None),
                tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('jumlah:Q', title='Jumlah', format=','),
                         alt.Tooltip('persen:Q', title='Persentase (%)', format='.1f'),
                         alt.Tooltip('rating_rata2:Q', title='Rating rata-rata', format='.2f')])
            teks = dasar.mark_text(align='left', dx=8, color=NAVY, fontSize=13, fontWeight=700).encode(text='teks:N')
            grafik((batang + teks).properties(height=K * 52 + 20), width='stretch')
        with kanan:
            rating = alt.Chart(dist).mark_circle(size=300, opacity=1, stroke=NAVY, strokeWidth=2.5).encode(
                x=alt.X('rating_rata2:Q', title='Rating rata-rata (1–5)', scale=alt.Scale(domain=[1, 5])),
                y=alt.Y('kode:N', sort=urutan_kode, title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8,
                                                                              labelFontSize=13)),
                color=alt.Color('cluster:N', scale=SKALA_CLUSTER, legend=None),
                tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('rating_rata2:Q', title='Rating', format='.2f'),
                         alt.Tooltip('persen_rating_1_2:Q', title='Rating 1–2 (%)', format='.1f')])
            garis = alt.Chart(dist.assign(awal=1.0)).mark_rule(color=NAVY, strokeWidth=3, opacity=.35).encode(
                x='awal:Q', x2='rating_rata2:Q', y=alt.Y('kode:N', sort=urutan_kode))
            nilai = rating.mark_text(dy=-19, color=NAVY, fontSize=12, fontWeight=700).encode(
                text=alt.Text('rating_rata2:Q', format='.2f'))
            grafik((garis + rating + nilai).properties(height=K * 52 + 20), width='stretch')
        html('<div class="note note-panel">Kiri: jumlah ulasan dan persentase. Kanan: rata-rata rating bintang tiap cluster '
             '(C = nomor cluster). Rating berasal dari ulasan asli, bukan input model.</div>')


# ===========================================================================
# TAB 2 — CLUSTER INSIGHTS
# ===========================================================================
with tab_clusters:
    html('<div style="height:6px"></div>')
    with st.container(key='panel_intro_cluster'):
        judul_panel('Eksplorasi 6 Cluster!', 'bintang')
        html('<div class="note note-panel">Kata kunci = rata-rata bobot TF-IDF tertinggi di cluster. Contoh ulasan = ulasan asli '
             'yang paling dekat ke pusat (centroid) cluster. Interpretasi disusun dari kata kunci dan contoh ulasan.</div>')
    html('<div style="height:18px"></div>')

    kartu = []
    for _, r in dist.sort_values('cluster').iterrows():
        c = int(r.cluster)
        acc = AKSEN_CLUSTER[c % len(AKSEN_CLUSTER)]
        chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[c][:8])
        quotes = ''.join(f'<div class="quote">“{escape(str(ulasan.at[i, "original_text"])[:170])}'
                         f'{"…" if len(str(ulasan.at[i, "original_text"])) > 170 else ""}”</div>' for i in WAKIL[c])
        interp = escape(INTERPRETASI.get(r.nama_cluster, 'Interpretasi belum ditulis untuk nama cluster ini.'))
        kartu.append(f"""
        <div class="ccard" style="--acc:{acc}">
          <div class="chead"><div class="ik">{ikon(IKON_NAMA.get(r.nama_cluster, 'grid'), 32)}</div>
            <div><div class="no outline-tipis">CLUSTER C{c}</div><div class="nm outline-tipis">{escape(r.nama_cluster)}</div></div></div>
          <div class="inner">
            <div class="barlab"><span>Porsi ulasan</span><span>{ribu(r.jumlah)} ulasan</span></div>
            {bar(r.persen * 100 / dist['persen'].max(), f'{r.persen:.1f}%', kecil=True)}
            <div class="barlab"><span>Rating rata-rata</span><span>{r.persen_rating_1_2:.0f}% rating 1–2</span></div>
            {bar((r.rating_rata2 - 1) * 25, f'{r.rating_rata2:.2f} / 5', kecil=True, warna='kuning')}
            <div class="mini-lab">Interpretasi</div><div class="cinterp">{interp}</div>
            <div class="mini-lab">Kata kunci dominan</div><div class="chips">{chips}</div>
            <div class="mini-lab">Contoh ulasan</div>{quotes}
          </div>
        </div>""")
    html('<div class="cgrid">' + ''.join(kartu) + '</div>')
    html('<div class="note note-panel" style="margin-top:12px">Bar porsi ulasan dibandingkan dengan cluster terbesar. '
         'Bar rating memakai skala 1–5.</div>')

    html('<div style="height:24px"></div>')
    with st.container(key='panel_jelajah'):
        judul_panel('Jelajahi Ulasan!', 'chat')
        j1, j2 = st.columns([1, 1.3])
        with j1:
            c_pilih = st.selectbox('Cluster', list(NAMA), format_func=lambda c: f'C{c} · {NAMA[c]}', key='jelajah_cluster')
        with j2:
            cari = st.text_input('Cari kata (opsional)', placeholder='mis. robux, fish it, login', key='jelajah_cari')
        anggota = ulasan[ulasan['cluster'] == c_pilih]
        if cari:
            anggota = anggota[anggota['original_text'].str.contains(cari, case=False, regex=False)]
        st.caption(f'{ribu(len(anggota))} ulasan cocok · menampilkan maksimal 20 ulasan acak')
        st.dataframe(anggota[['score', 'original_text']].sample(min(20, len(anggota)), random_state=0)
                     .rename(columns={'score': 'Rating', 'original_text': 'Ulasan asli'}),
                     hide_index=True, width='stretch',
                     column_config={'Rating': st.column_config.NumberColumn(width=80, format='%d ★'),
                                    'Ulasan asli': st.column_config.TextColumn(width='large')})


# ===========================================================================
# TAB 3 — PREDICTION LAB
# ===========================================================================
with tab_prediction:
    contoh = ['tolong kembalikan robux saya, item avatar yang aku beli dihapus',
              'game nya seru banget bisa mabar sama teman, apalagi fish it',
              'sering ngelag padahal wifi lancar', 'banyak bug tolong diperbaiki min']
    html('<div style="height:6px"></div>')
    lab_kiri, lab_kanan = st.columns([1, 1.1], gap='large')
    with lab_kiri:
        with st.container(key='panel_input'):
            judul_panel('Coba Model!', 'tabung')
            html('<div class="note note-panel">Ulasan diproses dengan pipeline yang sama, diubah ke TF-IDF dan ruang LSA, lalu '
                 'ditetapkan ke centroid terdekat model K-Means yang tersimpan.</div>')

            def isi_contoh():
                # Memilih contoh langsung mengisi kotak ulasan (widget ber-key harus diisi lewat session_state)
                v = st.session_state['contoh']
                st.session_state['input_ulasan'] = '' if v == '(tulis sendiri)' else v

            st.selectbox('Contoh ulasan', ['(tulis sendiri)'] + contoh, key='contoh', on_change=isi_contoh)
            teks = st.text_area('Ulasan', height=140, placeholder='Tulis ulasan Roblox di sini…', key='input_ulasan')
            if st.button('Predict Cluster!', type='primary', width='stretch'):
                st.session_state['hasil_prediksi'] = prediksi(teks, model, pp) if teks.strip() else None

    with lab_kanan:
        h = st.session_state.get('hasil_prediksi')
        if not h:
            html(f'<div class="placeholder">{ikon("tabung", 56)}<br><br>Hasil prediksi akan tampil di sini.<br>'
                 'Pilih contoh atau tulis ulasan, lalu klik <b>Predict Cluster!</b></div>')
        elif h['cluster'] == -1:
            html(f"""
            <div class="popup">
              <div class="ptitle-pink"><span class="ptitle outline" style="margin:0">Hasil Prediksi</span></div>
              <div class="hasil-nama outline">Tidak dikenali</div>
              <div class="mini-lab">Setelah preprocessing</div><div class="mono">{escape(h['bersih']) or '(kosong)'}</div>
              <div class="warn">Tidak ada kata yang dikenali model. Coba tulis ulasan yang lebih spesifik.</div>
            </div>""")
        else:
            peringatan = '' if pp.cukup_panjang(h['bersih']) else (
                f'<div class="warn">Hanya {len(h["bersih"].split())} token setelah preprocessing '
                f'(data latih minimal {pp.min_token}), jadi hasil kurang andal.</div>')
            chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[h['cluster']][:8])
            acc = AKSEN_CLUSTER[h['cluster'] % len(AKSEN_CLUSTER)]
            html(f"""
            <div class="popup">
              <div class="ptitle-pink">{ikon(IKON_NAMA.get(h['nama'], 'grid'), 34)}
                <span class="ptitle outline" style="margin:0">Hasil Prediksi</span></div>
              <div class="chead" style="--acc:{acc}"><div class="ik">{ikon(IKON_NAMA.get(h['nama'], 'grid'), 32)}</div>
                <div><div class="no outline-tipis">CLUSTER C{h['cluster']}</div>
                <div class="nm outline-tipis" style="font-size:1.35rem">{escape(h['nama'])}</div></div></div>
              <div class="mini-lab">Setelah preprocessing</div><div class="mono">{escape(h['bersih'])}</div>
              {peringatan}
              <div class="mini-lab">Kata kunci cluster</div><div class="chips">{chips}</div>
            </div>""")
            jarak_df = pd.DataFrame({'label': [bungkus(f'C{c} · {NAMA[c]}') for c in range(K)], 'jarak': h['jarak'],
                                     'terpilih': [c == h['cluster'] for c in range(K)]})
            html('<div style="height:14px"></div>')
            grafik_jarak = alt.Chart(jarak_df).mark_bar(cornerRadius=6, height=18, stroke=NAVY, strokeWidth=2).encode(
                y=alt.Y('label:N', sort=alt.EncodingSortField('jarak', order='ascending'), title=None,
                        axis=alt.Axis(labelExpr=LABEL_BARIS, labelLimit=240, ticks=False, domain=False)),
                x=alt.X('jarak:Q', title='Jarak ke centroid (kecil = dekat)'),
                color=alt.condition('datum.terpilih', alt.value(HIJAU), alt.value('#CFE6F3')),
                tooltip=[alt.Tooltip('label:N', title='Cluster'), alt.Tooltip('jarak:Q', title='Jarak', format='.3f')])
            grafik(grafik_jarak.properties(height=K * 56 + 10, title='Jarak ke setiap cluster'), width='stretch')

    html('<div style="height:24px"></div>')
    with st.container(key='panel_csv'):
        judul_panel('Prediksi Banyak Ulasan (CSV)', 'dokumen')
        html('<div class="note note-panel">Unggah file CSV dengan satu kolom teks ulasan. Setiap baris diprediksi dengan model '
             'yang sama, lalu hasilnya bisa diunduh.</div>')
        berkas = st.file_uploader('File CSV', type='csv', label_visibility='collapsed')
        if berkas is not None:
            df_in = pd.read_csv(berkas)
            u1, u2 = st.columns([1.4, 1])
            with u1:
                kolom = st.selectbox('Kolom teks ulasan', df_in.columns,
                                     index=list(df_in.columns).index('original_text') if 'original_text' in df_in else 0)
            with u2:
                st.write('')
                jalan = st.button('Prediksi semua', type='primary', width='stretch')
            if jalan:
                with st.spinner(f'Memproses {len(df_in):,} ulasan…'):
                    hasil = [prediksi(t, model, pp) for t in df_in[kolom].astype(str)]
                st.session_state['hasil_csv'] = df_in.assign(teks_bersih=[x['bersih'] for x in hasil],
                                                             cluster=[x['cluster'] for x in hasil],
                                                             nama_cluster=[x['nama'] for x in hasil])
                st.session_state['kolom_csv'] = kolom
            df_out = st.session_state.get('hasil_csv')
            if df_out is not None and st.session_state.get('kolom_csv') in df_out:
                hitung = df_out['nama_cluster'].value_counts().rename_axis('nama_cluster').reset_index(name='jumlah')
                hitung['label'] = hitung['nama_cluster'].map(bungkus)
                grafik(alt.Chart(hitung).mark_bar(cornerRadius=6, height=20, color=HIJAU, stroke=NAVY, strokeWidth=2).encode(
                    y=alt.Y('label:N', sort='-x', title=None, axis=alt.Axis(labelExpr=LABEL_BARIS, labelLimit=240, ticks=False)),
                    x=alt.X('jumlah:Q', title='Jumlah ulasan'), tooltip=['nama_cluster', 'jumlah'])
                    .properties(height=len(hitung) * 52 + 20), width='stretch')
                st.dataframe(df_out[[st.session_state['kolom_csv'], 'teks_bersih', 'nama_cluster']], hide_index=True, width='stretch')
                st.download_button('Download hasil prediksi (CSV)', df_out.to_csv(index=False).encode('utf-8'),
                                   'hasil_prediksi_cluster.csv', 'text/csv')


# ===========================================================================
# TAB 4 — EVALUATION
# ===========================================================================
def grafik_perbandingan(df, judul_sumbu, sorot):
    """Small multiples batang horizontal: satu panel per metrik (skala tiap metrik berbeda)."""
    metrik = [m for m in ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Coherence NPMI',
                          'Stabilitas (ARI)', 'Cluster terbesar (%)'] if m in df.columns]
    d = df[metrik].reset_index().rename(columns={df.index.name or 'index': judul_sumbu})
    d = d.melt(id_vars=judul_sumbu, var_name='Metrik', value_name='Nilai')
    d['dipilih'] = d[judul_sumbu] == sorot
    dasar = alt.Chart(d).encode(
        y=alt.Y(f'{judul_sumbu}:N', title=None, sort=list(df.index), axis=alt.Axis(labelLimit=200, ticks=False)),
        x=alt.X('Nilai:Q', title=None))
    batang = dasar.mark_bar(cornerRadius=5, height=15, stroke=NAVY, strokeWidth=1.5).encode(
        color=alt.condition('datum.dipilih', alt.value(HIJAU), alt.value('#BFE3F5')),
        tooltip=[judul_sumbu, 'Metrik', alt.Tooltip('Nilai:Q', format='.3f')])
    label = dasar.mark_text(align='left', dx=4, color=NAVY, fontSize=11, fontWeight=700).encode(
        text=alt.Text('Nilai:Q', format='.3f'))
    return (batang + label).properties(width=215, height=len(df) * 27 + 10).facet(
        facet=alt.Facet('Metrik:N', sort=metrik, title=None), columns=3).resolve_scale(x='independent')


with tab_evaluation:
    html('<div style="height:6px"></div>')
    with st.container(key='panel_metrik'):
        judul_panel('Evaluasi Model!', 'trofi')
        html("""
        <div class="mgrid">
         <div class="mcard"><b>Silhouette</b><br><span class="dir">↑ TINGGI</span><p>Seberapa jelas ulasan terpisah dari cluster lain (cosine).</p></div>
         <div class="mcard"><b>Davies-Bouldin</b><br><span class="dir">↓ RENDAH</span><p>Rasio sebaran di dalam cluster terhadap jarak antar cluster.</p></div>
         <div class="mcard"><b>Calinski-Harabasz</b><br><span class="dir">↑ TINGGI</span><p>Rasio variasi antar cluster terhadap variasi di dalam cluster.</p></div>
         <div class="mcard"><b>Coherence NPMI</b><br><span class="dir">↑ TINGGI</span><p>Apakah kata kunci cluster memang sering muncul bersama dalam satu ulasan.</p></div>
         <div class="mcard"><b>Stabilitas ARI</b><br><span class="dir">→ MENDEKATI 1</span><p>Konsistensi hasil K-Means antar 5 seed berbeda.</p></div>
        </div>
        <div class="note note-panel">Semua nilai berasal dari notebook penelitian (folder data/), tidak dihitung ulang di aplikasi.
        Pada teks ulasan yang pendek, silhouette umumnya kecil, sehingga keputusan tidak bergantung pada satu metrik saja.</div>""")

    html('<div style="height:24px"></div>')
    with st.container(key='panel_k'):
        judul_panel('Pemilihan Jumlah Cluster (k)', 'grid')
        html(f'<div class="note note-panel">K-Means dicoba untuk k = 2–12. Dipilih k terkecil ≥ 3 dengan cluster terbesar ≤ 40% '
             f'dokumen, yaitu <b>k = {K}</b> (garis putus-putus merah muda).</div>')
        ek = evaluasi['k'].reset_index()
        metrik_k = ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Coherence NPMI', 'Stabilitas (ARI)', 'Cluster terbesar (%)']
        panjang = ek.melt(id_vars='k', value_vars=[m for m in metrik_k if m in ek], var_name='Metrik', value_name='Nilai')
        dasar_k = alt.Chart(panjang)
        garis_k = dasar_k.mark_line(color=BIRU, strokeWidth=3.5, point=alt.OverlayMarkDef(color=KUNING, size=70, stroke=NAVY, strokeWidth=2)).encode(
            x=alt.X('k:O', title='k', axis=alt.Axis(labelAngle=0)), y=alt.Y('Nilai:Q', title=None, scale=alt.Scale(zero=False)),
            tooltip=['Metrik', 'k', alt.Tooltip('Nilai:Q', format='.3f')])
        aturan = dasar_k.transform_filter(f'datum.k == {K}').mark_rule(color=PINK, strokeDash=[6, 4], strokeWidth=2.5).encode(x='k:O')
        grafik_k = alt.layer(garis_k, aturan).properties(width=255, height=170).facet(
            facet=alt.Facet('Metrik:N', sort=metrik_k, title=None), columns=3).resolve_scale(y='independent')
        grafik(grafik_k, width='content')
        with st.expander('Tabel lengkap pemilihan k'):
            st.dataframe(evaluasi['k'].round(3), width='stretch')

    html('<div style="height:24px"></div>')
    with st.container(key='panel_algoritma'):
        judul_panel('Perbandingan Algoritma', 'tabung')
        html(f'<div class="note note-panel">Ketiga algoritma memakai k = {K}. Silhouette, Davies-Bouldin, dan Calinski-Harabasz '
             'dihitung di ruang LSA yang dioptimasi K-Means, sehingga cenderung menguntungkan K-Means. Coherence NPMI dan ukuran '
             'cluster terbesar lebih adil untuk membandingkan. Batang hijau = algoritma terpilih.</div>')
        grafik(grafik_perbandingan(evaluasi['algoritma'], 'Algoritma', model['algoritma']), width='content')

    html('<div style="height:24px"></div>')
    with st.container(key='panel_skenario'):
        judul_panel('Perbandingan Skenario', 'lapisan')
        html(f'<div class="note note-panel">K-Means k = {K} pada setiap representasi. Nilai antar skenario hanya indikasi, karena '
             'ruang fitur dan kosakatanya berbeda. Batang hijau = representasi utama (TF-IDF unigram + bigram).</div>')
        grafik(grafik_perbandingan(evaluasi['skenario'], 'Skenario', 'tfidf_unigram_bigram'), width='content')
        with st.expander('Tabel perbandingan algoritma & skenario'):
            st.dataframe(evaluasi['algoritma'].round(3), width='stretch')
            st.dataframe(evaluasi['skenario'].round(3), width='stretch')

    html('<div style="height:24px"></div>')
    with st.container(key='panel_aspect'):
        judul_panel('Cluster vs Aspect', 'chat')
        html('<div class="note note-panel">Persentase ulasan di tiap cluster yang memiliki Aspect tersebut (satu ulasan bisa punya '
             'lebih dari satu Aspect). Aspect tidak dipakai saat clustering; hanya pembanding setelahnya.</div>')
        nama_idx = evaluasi['aspect'].index.name or 'index'
        asp = evaluasi['aspect'].reset_index().melt(id_vars=nama_idx, var_name='Aspect', value_name='Persen')
        asp = asp.rename(columns={nama_idx: 'Cluster'})
        asp['label'] = asp['Cluster'].map(bungkus)
        panas = alt.Chart(asp).encode(
            x=alt.X('Aspect:N', title=None, axis=alt.Axis(labelAngle=0, orient='top', ticks=False, domain=False)),
            y=alt.Y('label:N', title=None, axis=alt.Axis(labelExpr=LABEL_BARIS, labelLimit=240, ticks=False, domain=False)))
        kotak = panas.mark_rect(cornerRadius=8, stroke=NAVY, strokeWidth=2).encode(
            color=alt.Color('Persen:Q', scale=alt.Scale(range=['#EAF7FF', '#9EDCF7', CYAN, '#1C7FC2']), legend=None),
            tooltip=['Cluster', 'Aspect', alt.Tooltip('Persen:Q', format='.1f')])
        angka = panas.mark_text(fontSize=13, fontWeight=700).encode(
            text=alt.Text('Persen:Q', format='.1f'),
            color=alt.condition('datum.Persen > 65', alt.value('#FFFFFF'), alt.value(NAVY)))
        grafik((kotak + angka).properties(height=len(evaluasi['aspect']) * 46 + 30), width='stretch')


# ===========================================================================
# FOOTER 
# ===========================================================================
html(f"""
<div class="panel footer">
  <div class="inner inner-putih"><div class="mini-lab" style="margin-top:0">Final Project</div>
    <div><b>Text Mining — Kelompok 9</b><br>Program Studi Sains Data<br>Departemen Statistika, ITS</div></div>
  <div class="inner inner-putih"><div class="mini-lab" style="margin-top:0">Dataset</div>
    <div><a href="https://zenodo.org/records/17982361" target="_blank">Roblox App Reviews for Aspect-Based Sentiment
    Analysis</a> (Zenodo)<br>Lisensi data: CC BY 4.0</div></div>
  <div class="inner inner-putih"><div class="mini-lab" style="margin-top:0">Model</div>
    <div>TF-IDF unigram + bigram<br>LSA {n_komponen} komponen + {escape(model['algoritma'])} (k = {K})</div></div>
</div>""")
