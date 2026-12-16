"""ROBLOX REVIEW INTELLIGENCE dashboard Streamlit Final Project Text Mining (Kelompok 9).

Satu halaman: Hero → Dataset Overview → Cluster Distribution → Cluster Intelligence
→ Review Prediction Lab → Model Evaluation Center → Footer.

Jalankan:  streamlit run app.py
"""
from html import escape
from pathlib import Path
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
FONT_JUDUL = 'Space Grotesk'    # judul, nama cluster, angka besar
FONT_TEKS = 'Inter'             # teks biasa, label widget
FONT_MONO = 'JetBrains Mono'    # label kecil berhuruf kapital, angka di grafik
# Ketebalan yang diminta dari Google Fonts. Jika sebuah font hanya punya satu ketebalan
# (mis. 'Press Start 2P' hanya 400), ubah bobotnya menjadi '400' agar font tetap termuat.
BOBOT = {FONT_JUDUL: '500;600;700', FONT_TEKS: '400;500;600', FONT_MONO: '400;500'}


def url_google_font(nama, bobot):
    return f"https://fonts.googleapis.com/css2?family={nama.replace(' ', '+')}:wght@{bobot}&display=swap"


# Satu @import per font: jika satu font gagal dimuat, font lain tetap tampil
IMPORT_FONT = '\n'.join(f"@import url('{url_google_font(f, BOBOT[f])}');" for f in dict.fromkeys(BOBOT))
CSS_JUDUL = f"'{FONT_JUDUL}', 'Inter', sans-serif"
CSS_TEKS = f"'{FONT_TEKS}', 'Segoe UI', Helvetica, Arial, sans-serif"
CSS_MONO = f"'{FONT_MONO}', Consolas, Menlo, monospace"

# Palet warna (sesuai konsep desain)
BG, CARD, SURFACE = '#080D1B', '#101A2E', '#16243B'
BLUE, CYAN, GREEN = '#168BFF', '#00D9FF', '#00D084'
TEXT, MUTED, BORDER = '#F4F7FC', '#9AAAC0', 'rgba(80, 150, 220, 0.20)'
MONO = CSS_MONO.replace("'", '')   # untuk grafik Altair
RIBU_LABEL = "replace(format(datum.value, ','), /,/g, '.')"   # 1,000 -> 1.000
AKSEN_CLUSTER = ['#168BFF', '#00D9FF', '#00D084', '#5B9BFF', '#33C3E8', '#7FB8FF']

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


# ===========================================================================
# 2. GAYA VISUAL (CSS) & TEMA GRAFIK
# ===========================================================================
def gambar_hero():
    """Jika ada assets/hero.jpg|png (mis. cover presentasi milik kelompok), pakai sebagai latar hero."""
    for nama in ['hero.jpg', 'hero.jpeg', 'hero.png', 'hero.webp']:
        p = ASSET_DIR / nama
        if p.exists():
            mime = 'png' if p.suffix == '.png' else ('webp' if p.suffix == '.webp' else 'jpeg')
            return f"url('data:image/{mime};base64,{base64.b64encode(p.read_bytes()).decode()}')"
    return None


HERO_IMG = gambar_hero()
HERO_BG = (f"linear-gradient(100deg, rgba(8,13,27,.96) 0%, rgba(8,13,27,.86) 45%, rgba(8,13,27,.55) 100%), "
           f"{HERO_IMG} center/cover no-repeat") if HERO_IMG else \
          "radial-gradient(circle at 85% 20%, rgba(22,139,255,.28), transparent 45%), " \
          "radial-gradient(circle at 70% 90%, rgba(0,217,255,.14), transparent 40%), " \
          f"linear-gradient(135deg, {BG} 0%, #0B1630 60%, #0E2148 100%)"

st.markdown(f"""
<style>
{IMPORT_FONT}

html, body, .stMarkdown, p, label, input, textarea, [data-testid="stWidgetLabel"] {{ font-family: {CSS_TEKS}; }}
[data-testid="stMarkdownContainer"] div, [data-testid="stMarkdownContainer"] span {{ font-family: {CSS_TEKS}; }}
[data-testid="stIconMaterial"], [class*="material-symbols"] {{ font-family: 'Material Symbols Rounded' !important; }}
[data-testid="stAppViewContainer"] {{
  background:
    linear-gradient(rgba(22,139,255,.035) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(22,139,255,.035) 1px, transparent 1px) 0 0/44px 44px,
    {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a {{ display: none !important; }}
.block-container {{ max-width: 1240px; padding-top: 1.2rem; padding-bottom: 2rem; }}
h1, h2, h3, h4 {{ font-family: {CSS_JUDUL} !important; color: {TEXT}; letter-spacing: -.01em; }}

/* ---------- HERO ---------- */
.hero {{ position: relative; overflow: hidden; border: 1px solid {BORDER}; border-radius: 20px;
  padding: 64px 56px 56px; background: {HERO_BG}; box-shadow: 0 0 60px rgba(22,139,255,.10) inset; }}
.hero::after {{ content: ''; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(rgba(0,217,255,.06) 1px, transparent 1px) 0 0/28px 28px,
              linear-gradient(90deg, rgba(0,217,255,.06) 1px, transparent 1px) 0 0/28px 28px;
  -webkit-mask-image: linear-gradient(90deg, transparent 35%, #000 100%); mask-image: linear-gradient(90deg, transparent 35%, #000 100%); }}
.hero-kicker {{ font-family: {CSS_MONO}; font-size: .78rem; letter-spacing: .22em; color: {CYAN}; }}
.hero h1 {{ font-size: clamp(2.1rem, 5vw, 3.7rem); line-height: 1.02; margin: 14px 0 10px; font-weight: 700;
  background: linear-gradient(90deg, {TEXT} 0%, {TEXT} 55%, {CYAN} 100%); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; text-shadow: 0 0 40px rgba(22,139,255,.25); position: relative; z-index: 2; }}
.hero-sub {{ font-family: {CSS_JUDUL}; font-size: clamp(1.05rem, 2vw, 1.35rem); color: {TEXT}; opacity: .92;
  margin-bottom: 14px; position: relative; z-index: 2; }}
.hero-desc {{ color: {MUTED}; max-width: 640px; line-height: 1.65; position: relative; z-index: 2; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 26px; position: relative; z-index: 2; }}
.badge {{ font-family: {CSS_MONO}; font-size: .74rem; letter-spacing: .14em; color: {TEXT};
  padding: 7px 14px; border: 1px solid rgba(0,217,255,.45); border-radius: 999px; background: rgba(22,139,255,.10);
  box-shadow: 0 0 14px rgba(0,217,255,.12); }}
.hero-title-block {{ font-family: {CSS_JUDUL}; font-size: .82rem; color: {MUTED}; margin-top: 22px;
  max-width: 720px; line-height: 1.5; position: relative; z-index: 2; text-transform: uppercase; letter-spacing: .04em; }}
.cubes {{ position: absolute; right: 48px; top: 50%; transform: translateY(-50%); width: 300px; height: 300px; z-index: 1; opacity: .9; }}

/* ---------- SECTION HEADER ---------- */
.sec {{ margin: 64px 0 22px; }}
.sec-no {{ font-family: {CSS_MONO}; color: {CYAN}; font-size: .78rem; letter-spacing: .2em; }}
.sec h2 {{ font-size: clamp(1.5rem, 3vw, 2.05rem); margin: 6px 0 6px; padding: 0; }}
.sec p {{ color: {MUTED}; margin: 0; max-width: 780px; line-height: 1.6; }}
.sec-line {{ height: 1px; margin-top: 16px; background: linear-gradient(90deg, {BLUE}, rgba(0,217,255,.25) 35%, transparent 80%); }}

/* ---------- KPI ---------- */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; }}
.kpi {{ background: linear-gradient(160deg, {CARD}, {SURFACE}); border: 1px solid {BORDER}; border-radius: 16px;
  padding: 22px 22px 18px; position: relative; overflow: hidden; }}
.kpi::before {{ content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: linear-gradient({CYAN}, {BLUE}); }}
.kpi-ico {{ width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
  background: rgba(22,139,255,.14); border: 1px solid rgba(0,217,255,.3); margin-bottom: 14px; }}
.kpi-val {{ font-family: {CSS_JUDUL}; font-size: 2.3rem; font-weight: 700; color: {TEXT}; line-height: 1; }}
.kpi-lab {{ color: {MUTED}; font-size: .9rem; margin-top: 8px; }}
.kpi-note {{ font-family: {CSS_MONO}; color: {CYAN}; font-size: .7rem; letter-spacing: .08em; margin-top: 6px; }}

/* ---------- PANEL & CARD ---------- */
.panel {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px; padding: 20px 22px; }}
.cgrid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
.ccard {{ background: linear-gradient(170deg, {CARD} 0%, {SURFACE} 100%); border: 1px solid {BORDER};
  border-radius: 16px; padding: 22px; border-top: 3px solid var(--acc); }}
.ccard-head {{ display: flex; align-items: flex-start; gap: 12px; }}
.cno {{ font-family: {CSS_MONO}; font-size: .8rem; color: var(--acc); border: 1px solid var(--acc);
  border-radius: 8px; padding: 3px 8px; white-space: nowrap; }}
.cname {{ font-family: {CSS_JUDUL}; font-weight: 600; font-size: 1.12rem; color: {TEXT}; line-height: 1.3; }}
.cstats {{ display: flex; gap: 18px; margin: 14px 0 12px; flex-wrap: wrap; }}
.cstat b {{ display: block; font-family: {CSS_JUDUL}; font-size: 1.25rem; color: {TEXT}; }}
.cstat span {{ font-size: .75rem; color: {MUTED}; }}
.cinterp {{ color: #C9D4E5; font-size: .9rem; line-height: 1.55; margin-bottom: 12px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
.chip {{ font-size: .76rem; color: {TEXT}; background: rgba(22,139,255,.12); border: 1px solid rgba(22,139,255,.32);
  border-radius: 6px; padding: 3px 8px; }}
.quote {{ font-size: .84rem; color: {MUTED}; border-left: 2px solid var(--acc); padding: 4px 0 4px 12px; margin: 8px 0;
  line-height: 1.5; font-style: italic; }}
.mini-lab {{ font-family: {CSS_MONO}; font-size: .68rem; letter-spacing: .16em; color: {MUTED}; margin: 4px 0 6px; }}

/* ---------- PREDICTION RESULT ---------- */
.result {{ border: 1px solid rgba(0,217,255,.45); border-radius: 16px; padding: 22px;
  background: radial-gradient(circle at 100% 0%, rgba(0,217,255,.14), transparent 50%), {CARD};
  box-shadow: 0 0 30px rgba(0,217,255,.10); }}
.result-no {{ font-family: {CSS_MONO}; color: {CYAN}; letter-spacing: .14em; font-size: .78rem; }}
.result-name {{ font-family: {CSS_JUDUL}; font-size: 1.6rem; font-weight: 700; color: {TEXT}; margin: 6px 0 14px; }}
.mono {{ font-family: {CSS_MONO}; font-size: .85rem; color: {CYAN}; background: rgba(0,217,255,.07);
  border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 12px; word-break: break-word; }}
.warn {{ color: #FFD27A; font-size: .85rem; margin-top: 10px; }}
.placeholder {{ border: 1px dashed {BORDER}; border-radius: 16px; padding: 40px 24px; text-align: center; color: {MUTED}; }}

/* ---------- METRIC GUIDE ---------- */
.mgrid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 8px; }}
.mcard {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px; }}
.mcard b {{ font-family: {CSS_JUDUL}; color: {TEXT}; }}
.mcard .dir {{ display: block; margin-top: 3px; font-family: {CSS_MONO}; font-size: .7rem; color: {GREEN}; letter-spacing: .08em; }}
.mcard p {{ color: {MUTED}; font-size: .82rem; margin: 6px 0 0; line-height: 1.45; }}
.note {{ color: {MUTED}; font-size: .84rem; line-height: 1.55; }}
.sub-title {{ font-family: {CSS_JUDUL}; font-size: 1.15rem; font-weight: 600; color: {TEXT}; margin: 28px 0 4px; }}

/* ---------- FOOTER ---------- */
.footer {{ margin-top: 72px; border-top: 1px solid {BORDER}; padding: 28px 4px 8px; display: flex; flex-wrap: wrap;
  justify-content: space-between; gap: 16px; color: {MUTED}; font-size: .85rem; line-height: 1.6; }}
.footer b {{ color: {TEXT}; font-family: {CSS_JUDUL}; }}
.footer a {{ color: {CYAN}; text-decoration: none; }}

/* ---------- WIDGET STREAMLIT ---------- */
.stButton > button, .stDownloadButton > button {{ border-radius: 10px; font-weight: 600; border: 1px solid rgba(0,217,255,.5); }}
.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, {BLUE}, #0FA8FF); border: none;
  box-shadow: 0 0 18px rgba(22,139,255,.35); }}
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {{ background: {SURFACE}; border-radius: 10px; }}
[data-testid="stFileUploaderDropzone"] {{ background: {SURFACE}; border: 1px dashed rgba(0,217,255,.35); }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}

@media (max-width: 900px) {{
  .cubes {{ display: none; }}
  .hero {{ padding: 40px 24px 36px; }}
  .cgrid {{ grid-template-columns: 1fr; }}
}}

/* ---------- TOP NAVIGATION TABS ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  gap: 8px;
  border-bottom: 1px solid rgba(80, 150, 220, 0.20);
  background: rgba(16, 26, 46, 0.72);
  padding: 8px 10px 0;
  border-radius: 14px 14px 0 0;
}}
[data-testid="stTabs"] button[role="tab"] {{
  color: #9AAAC0;
  font-family: {CSS_JUDUL};
  font-weight: 600;
  border-radius: 10px 10px 0 0;
  padding: 12px 18px;
}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
  color: #00D9FF;
  background: rgba(22, 139, 255, 0.12);
  border-bottom: 2px solid #00D9FF;
}}
[data-testid="stTabs"] button[role="tab"]:hover {{
  color: #F4F7FC;
}}

</style>
""", unsafe_allow_html=True)


def tema_altair():
    return {'config': {
        'background': 'transparent', 'view': {'stroke': 'transparent'},
        'font': CSS_TEKS.replace("'", ''),
        'axis': {'labelColor': MUTED, 'titleColor': MUTED, 'gridColor': 'rgba(154,170,192,0.12)',
                 'domainColor': 'rgba(154,170,192,0.25)', 'tickColor': 'rgba(154,170,192,0.25)',
                 'labelFontSize': 12, 'titleFontSize': 12, 'titleFontWeight': 500},
        'legend': {'labelColor': MUTED, 'titleColor': MUTED, 'labelFontSize': 12},
        'header': {'labelColor': TEXT, 'labelFontSize': 13, 'labelFont': CSS_JUDUL.replace("'", ''), 'title': None},
        'title': {'color': TEXT, 'font': CSS_JUDUL.replace("'", ''), 'fontSize': 14, 'anchor': 'start'},
    }}


alt.theme.register('roblox_dark', enable=True)(tema_altair)


def ribu(n):
    """Format ribuan ala Indonesia: 7364 -> 7.364"""
    return f'{int(n):,}'.replace(',', '.')


def section(no, judul, deskripsi):
    st.markdown(f'<div class="sec"><div class="sec-no">{no}</div><h2>{judul}</h2>'
                f'<p>{deskripsi}</p><div class="sec-line"></div></div>', unsafe_allow_html=True)


IKON = {
    'doc': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00D9FF" stroke-width="2"><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/></svg>',
    'grid': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00D9FF" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
    'layers': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00D9FF" stroke-width="2"><path d="M12 3 2 8l10 5 10-5z"/><path d="m2 13 10 5 10-5"/><path d="m2 17.5 10 5 10-5" opacity=".5"/></svg>',
    'flask': '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#00D9FF" stroke-width="2"><path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2h12.4a1.5 1.5 0 0 0 1.3-2L14 9V3"/><path d="M7 15h10"/></svg>',
}

# Dekorasi hero: kubus isometrik (motif blok khas game, dibuat sendiri — bukan logo/aset Roblox)
CUBES_SVG = """
<svg class="cubes" viewBox="0 0 300 300" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="gt" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2AA3FF"/><stop offset="1" stop-color="#168BFF"/></linearGradient>
  <linearGradient id="gl" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0F4C8F"/><stop offset="1" stop-color="#0A2A55"/></linearGradient>
  <linearGradient id="gr" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0C6AC4"/><stop offset="1" stop-color="#083B78"/></linearGradient>
  <filter id="glow"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 </defs>
 <g filter="url(#glow)" stroke="#00D9FF" stroke-opacity=".55" stroke-width="1">
  <g transform="translate(150 70)"><path d="M0 0 60 34 0 68-60 34z" fill="url(#gt)"/><path d="M-60 34 0 68v72l-60-34z" fill="url(#gl)"/><path d="M60 34 0 68v72l60-34z" fill="url(#gr)"/></g>
  <g transform="translate(78 150) scale(.62)"><path d="M0 0 60 34 0 68-60 34z" fill="url(#gt)"/><path d="M-60 34 0 68v72l-60-34z" fill="url(#gl)"/><path d="M60 34 0 68v72l60-34z" fill="url(#gr)"/></g>
  <g transform="translate(236 168) scale(.45)"><path d="M0 0 60 34 0 68-60 34z" fill="url(#gt)"/><path d="M-60 34 0 68v72l-60-34z" fill="url(#gl)"/><path d="M60 34 0 68v72l60-34z" fill="url(#gr)"/></g>
  <g transform="translate(212 40) scale(.28)" opacity=".8"><path d="M0 0 60 34 0 68-60 34z" fill="url(#gt)"/><path d="M-60 34 0 68v72l-60-34z" fill="url(#gl)"/><path d="M60 34 0 68v72l60-34z" fill="url(#gr)"/></g>
 </g>
 <g fill="#00D9FF"><circle cx="40" cy="60" r="2"/><circle cx="270" cy="250" r="2.5"/><circle cx="120" cy="270" r="1.8"/><circle cx="285" cy="110" r="1.5"/></g>
</svg>"""


# ===========================================================================
# ===========================================================================
# NAVIGASI UTAMA
# ===========================================================================
tab_overview, tab_clusters, tab_prediction, tab_evaluation = st.tabs([
    "01  Overview",
    "02  Cluster Insights",
    "03  Prediction Lab",
    "04  Evaluation",
])


with tab_overview:
    # A. HERO
    # ===========================================================================
    st.markdown(f"""
    <div class="hero">
      {'' if HERO_IMG else CUBES_SVG}
      <div class="hero-kicker">FINAL PROJECT · TEXT MINING · KELOMPOK 9</div>
      <h1>ROBLOX REVIEW<br>INTELLIGENCE</h1>
      <div class="hero-sub">Understanding Player Experience Through Unsupervised Learning</div>
      <div class="hero-desc">Ribuan ulasan pemain Roblox di Google Play dikelompokkan berdasarkan kemiripan isi,
      tanpa label, untuk menemukan topik pengalaman pemain: dari keluhan Robux dan bug hingga
      keseruan bermain bersama teman.</div>
      <div class="badges"><span class="badge">TEXT MINING</span><span class="badge">TF-IDF</span>
      <span class="badge">LSA</span><span class="badge">K-MEANS</span></div>
      <div class="hero-title-block">Analisis Pengelompokan Ulasan Pengguna Aplikasi Roblox Menggunakan Pendekatan
      Text Clustering Berbasis TF-IDF dan Unsupervised Learning</div>
    </div>
    """, unsafe_allow_html=True)


    # ===========================================================================
    # B. DATASET OVERVIEW
    # ===========================================================================
    section('01. DATASET OVERVIEW', 'Ringkasan Data & Model',
            'Ulasan Google Play periode 5–18 Desember 2025 yang lolos tahap cleaning dan preprocessing, '
            'lalu direpresentasikan dengan TF-IDF unigram + bigram.')

    n_komponen = int(model['svd'].n_components)
    n_algo, n_sken = len(evaluasi['algoritma']), len(evaluasi['skenario'])
    kpi = [
        ('doc', ribu(len(ulasan)), 'Ulasan setelah preprocessing', f'{ribu(N_VALID)} TERKLASTER'),
        ('grid', f'{K}', 'Jumlah cluster', model['algoritma'].upper()),
        ('layers', f'{n_komponen}', 'Komponen LSA', 'TRUNCATED SVD + L2'),
        ('flask', f'{n_algo} + {n_sken}', 'Algoritma + skenario dievaluasi', 'K-MEANS · WARD · NMF'),
    ]
    st.markdown('<div class="kpis">' + ''.join(
        f'<div class="kpi"><div class="kpi-ico">{IKON[i]}</div><div class="kpi-val">{v}</div>'
        f'<div class="kpi-lab">{lab}</div><div class="kpi-note">{note}</div></div>' for i, v, lab, note in kpi)
        + '</div>', unsafe_allow_html=True)


    # ===========================================================================
    # C. CLUSTER DISTRIBUTION
    # ===========================================================================
    section('02. CLUSTER DISTRIBUTION', 'Distribusi Ulasan per Cluster',
            'Jumlah dan persentase ulasan pada setiap cluster hasil K-Means, beserta rata-rata rating bintang '
            '(rating tidak dipakai saat clustering).')

    dist = ringkasan[['cluster', 'nama_cluster', 'jumlah', 'rating_rata2', 'persen_rating_1_2']].copy()
    dist['persen'] = 100 * dist['jumlah'] / dist['jumlah'].sum()
    dist['label'] = dist['cluster'].astype(str) + ' · ' + dist['nama_cluster']
    dist['kode'] = 'C' + dist['cluster'].astype(str)
    dist['teks'] = dist.apply(lambda r: f"{ribu(r.jumlah)}  ({r.persen:.1f}%)", axis=1)
    urutan = dist.sort_values('jumlah', ascending=False)['label'].tolist()
    urutan_kode = dist.sort_values('jumlah', ascending=False)['kode'].tolist()

    kiri, kanan = st.columns([1.65, 1], gap='large')
    with kiri:
        dasar = alt.Chart(dist).encode(
            y=alt.Y('label:N', sort=urutan, title=None, axis=alt.Axis(labelLimit=420, labelFontSize=13, labelColor=TEXT,
                                                                      labelPadding=10, ticks=False, domain=False)),
            x=alt.X('jumlah:Q', title='Jumlah ulasan', axis=alt.Axis(grid=True, tickCount=5, labelExpr=RIBU_LABEL),
                    scale=alt.Scale(domain=[0, dist['jumlah'].max() * 1.28])))
        batang = dasar.mark_bar(cornerRadiusEnd=6, height=26).encode(
            color=alt.Color('cluster:N', scale=alt.Scale(domain=list(range(K)), range=AKSEN_CLUSTER), legend=None),
            tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('jumlah:Q', title='Jumlah', format=','),
                     alt.Tooltip('persen:Q', title='Persentase (%)', format='.1f'),
                     alt.Tooltip('rating_rata2:Q', title='Rating rata-rata', format='.2f')])
        teks = dasar.mark_text(align='left', dx=8, color=TEXT, fontSize=12, font=MONO).encode(text='teks:N')
        st.altair_chart((batang + teks).properties(height=K * 52 + 20), width='stretch')
    with kanan:
        rating = alt.Chart(dist).mark_circle(size=260, opacity=.95, stroke=BG, strokeWidth=2).encode(
            x=alt.X('rating_rata2:Q', title='Rating rata-rata (1–5)', scale=alt.Scale(domain=[1, 5])),
            y=alt.Y('kode:N', sort=urutan_kode, title=None,
                    axis=alt.Axis(labelColor=TEXT, labelFont=MONO, ticks=False, domain=False, labelPadding=8)),
            color=alt.Color('cluster:N', scale=alt.Scale(domain=list(range(K)), range=AKSEN_CLUSTER), legend=None),
            tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('rating_rata2:Q', title='Rating', format='.2f'),
                     alt.Tooltip('persen_rating_1_2:Q', title='Rating 1–2 (%)', format='.1f')])
        garis = alt.Chart(dist.assign(awal=1.0)).mark_rule(color='rgba(154,170,192,.25)', strokeWidth=2).encode(
            x='awal:Q', x2='rating_rata2:Q', y=alt.Y('kode:N', sort=urutan_kode))
        nilai = rating.mark_text(dy=-16, color=TEXT, fontSize=11, font=MONO).encode(
            text=alt.Text('rating_rata2:Q', format='.2f'))
        st.altair_chart((garis + rating + nilai).properties(height=K * 52 + 20), width='stretch')
    st.markdown('<div class="note">Kiri: jumlah ulasan dan persentase. Kanan: rata-rata rating bintang tiap cluster (C = nomor cluster). '
                'Rating berasal dari ulasan asli, bukan input model.</div>', unsafe_allow_html=True)


    # ===========================================================================
with tab_clusters:
    # D. CLUSTER INTELLIGENCE
    # ===========================================================================
    section('03. CLUSTER INTELLIGENCE', 'Eksplorasi Enam Cluster',
            'Kata kunci = rata-rata bobot TF-IDF tertinggi di cluster. Contoh ulasan = ulasan asli yang paling dekat '
            'ke pusat (centroid) cluster. Interpretasi disusun dari kata kunci dan contoh ulasan.')

    kartu = []
    for _, r in dist.sort_values('cluster').iterrows():
        c = int(r.cluster)
        acc = AKSEN_CLUSTER[c % len(AKSEN_CLUSTER)]
        chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[c][:8])
        quotes = ''.join(f'<div class="quote">“{escape(str(ulasan.at[i, "original_text"])[:180])}'
                         f'{"…" if len(str(ulasan.at[i, "original_text"])) > 180 else ""}”</div>' for i in WAKIL[c])
        interp = escape(INTERPRETASI.get(r.nama_cluster, 'Interpretasi belum ditulis untuk nama cluster ini.'))
        kartu.append(f"""
        <div class="ccard" style="--acc:{acc}">
          <div class="ccard-head"><span class="cno">C{c}</span><div class="cname">{escape(r.nama_cluster)}</div></div>
          <div class="cstats">
            <div class="cstat"><b>{ribu(r.jumlah)}</b><span>ulasan</span></div>
            <div class="cstat"><b>{r.persen:.1f}%</b><span>dari total</span></div>
            <div class="cstat"><b>{r.rating_rata2:.2f}</b><span>rating rata-rata</span></div>
            <div class="cstat"><b>{r.persen_rating_1_2:.0f}%</b><span>rating 1–2</span></div>
          </div>
          <div class="cinterp">{interp}</div>
          <div class="mini-lab">KATA KUNCI DOMINAN</div><div class="chips">{chips}</div>
          <div class="mini-lab">CONTOH ULASAN</div>{quotes}
        </div>""")
    st.markdown('<div class="cgrid">' + ''.join(kartu) + '</div>', unsafe_allow_html=True)

    # Penjelajah ulasan per cluster (fitur "Jelajahi cluster" versi lama)
    st.markdown('<div class="sub-title">Jelajahi ulasan</div>'
                '<div class="note">Pilih cluster dan cari kata untuk melihat ulasan asli di dalamnya.</div>',
                unsafe_allow_html=True)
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
with tab_prediction:
    # E. REVIEW PREDICTION LAB
    # ===========================================================================
    section('04. REVIEW PREDICTION LAB', 'Coba Model',
            'Ulasan baru diproses dengan pipeline preprocessing yang sama, diubah ke TF-IDF dan ruang LSA, lalu '
            'ditetapkan ke centroid terdekat dari model K-Means yang tersimpan.')

    contoh = ['tolong kembalikan robux saya, item avatar yang aku beli dihapus',
              'game nya seru banget bisa mabar sama teman, apalagi fish it',
              'sering ngelag padahal wifi lancar', 'banyak bug tolong diperbaiki min']

    lab_kiri, lab_kanan = st.columns([1, 1.15], gap='large')
    with lab_kiri:
        def isi_contoh():
            # Memilih contoh langsung mengisi kotak ulasan (widget ber-key harus diisi lewat session_state)
            v = st.session_state['contoh']
            st.session_state['input_ulasan'] = '' if v == '(tulis sendiri)' else v

        st.selectbox('Contoh ulasan', ['(tulis sendiri)'] + contoh, key='contoh', on_change=isi_contoh)
        teks = st.text_area('Ulasan', height=130, placeholder='Tulis ulasan Roblox di sini…', key='input_ulasan')
        if st.button('Predict Cluster', type='primary', width='stretch'):
            st.session_state['hasil_prediksi'] = prediksi(teks, model, pp) if teks.strip() else None

    with lab_kanan:
        h = st.session_state.get('hasil_prediksi')
        if not h:
            st.markdown('<div class="placeholder">Hasil prediksi akan tampil di sini.<br>'
                        'Pilih contoh atau tulis ulasan, lalu klik <b>Predict Cluster</b>.</div>', unsafe_allow_html=True)
        elif h['cluster'] == -1:
            st.markdown(f'<div class="result"><div class="result-no">TIDAK DIKENALI</div>'
                        f'<div class="result-name">Tidak ada kata yang dikenali model</div>'
                        f'<div class="mini-lab">SETELAH PREPROCESSING</div><div class="mono">{escape(h["bersih"]) or "(kosong)"}</div>'
                        f'<div class="note" style="margin-top:10px">Coba tulis ulasan yang lebih spesifik.</div></div>',
                        unsafe_allow_html=True)
        else:
            peringatan = '' if pp.cukup_panjang(h['bersih']) else (
                f'<div class="warn">Hanya {len(h["bersih"].split())} token setelah preprocessing '
                f'(data latih minimal {pp.min_token}), jadi hasil kurang andal.</div>')
            chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[h['cluster']][:8])
            st.markdown(f"""
            <div class="result">
              <div class="result-no">PREDIKSI · CLUSTER C{h['cluster']}</div>
              <div class="result-name">{escape(h['nama'])}</div>
              <div class="mini-lab">SETELAH PREPROCESSING</div><div class="mono">{escape(h['bersih'])}</div>
              {peringatan}
              <div class="mini-lab" style="margin-top:14px">KATA KUNCI CLUSTER</div><div class="chips">{chips}</div>
            </div>""", unsafe_allow_html=True)
            jarak_df = pd.DataFrame({'label': [f'C{c} · {NAMA[c]}' for c in range(K)], 'jarak': h['jarak'],
                                     'terpilih': [c == h['cluster'] for c in range(K)]})
            st.markdown('<div class="mini-lab" style="margin-top:18px">JARAK KE SETIAP CLUSTER</div>', unsafe_allow_html=True)
            grafik_jarak = alt.Chart(jarak_df).mark_bar(cornerRadiusEnd=4, height=18).encode(
                y=alt.Y('label:N', sort=alt.EncodingSortField('jarak', order='ascending'), title=None,
                        axis=alt.Axis(labelLimit=360, labelColor=TEXT, ticks=False, domain=False)),
                x=alt.X('jarak:Q', title='Jarak ke centroid (makin kecil makin dekat)'),
                color=alt.condition('datum.terpilih', alt.value(CYAN), alt.value('#2B3E5C')),
                tooltip=[alt.Tooltip('label:N', title='Cluster'), alt.Tooltip('jarak:Q', title='Jarak', format='.3f')])
            st.altair_chart(grafik_jarak.properties(height=K * 40 + 10), width='stretch')

    st.markdown('<div class="sub-title">Prediksi banyak ulasan (CSV)</div>'
                '<div class="note">Unggah file CSV dengan satu kolom teks ulasan. Setiap baris diprediksi dengan model '
                'yang sama, lalu hasilnya bisa diunduh.</div>', unsafe_allow_html=True)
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
            st.altair_chart(alt.Chart(hitung).mark_bar(cornerRadiusEnd=5, height=20, color=BLUE).encode(
                y=alt.Y('nama_cluster:N', sort='-x', title=None, axis=alt.Axis(labelLimit=380, labelColor=TEXT, ticks=False)),
                x=alt.X('jumlah:Q', title='Jumlah ulasan'), tooltip=['nama_cluster', 'jumlah'])
                .properties(height=len(hitung) * 34 + 20), width='stretch')
            st.dataframe(df_out[[st.session_state['kolom_csv'], 'teks_bersih', 'nama_cluster']], hide_index=True, width='stretch')
            st.download_button('Download hasil prediksi (CSV)', df_out.to_csv(index=False).encode('utf-8'),
                               'hasil_prediksi_cluster.csv', 'text/csv')


    # ===========================================================================
with tab_evaluation:
    # F. MODEL EVALUATION CENTER
    # ===========================================================================
    section('05. MODEL EVALUATION CENTER', 'Evaluasi Model',
            'Semua nilai berasal dari notebook penelitian (file evaluasi di folder data/), tidak dihitung ulang di aplikasi.')

    st.markdown(f"""
    <div class="mgrid">
     <div class="mcard"><b>Silhouette</b> <span class="dir">↑ TINGGI</span><p>Seberapa jelas ulasan terpisah dari cluster lain (cosine).</p></div>
     <div class="mcard"><b>Davies-Bouldin</b> <span class="dir">↓ RENDAH</span><p>Rasio sebaran di dalam cluster terhadap jarak antar cluster.</p></div>
     <div class="mcard"><b>Calinski-Harabasz</b> <span class="dir">↑ TINGGI</span><p>Rasio variasi antar cluster terhadap variasi di dalam cluster.</p></div>
     <div class="mcard"><b>Coherence NPMI</b> <span class="dir">↑ TINGGI</span><p>Apakah kata kunci cluster memang sering muncul bersama dalam satu ulasan.</p></div>
     <div class="mcard"><b>Stabilitas ARI</b> <span class="dir">→ MENDEKATI 1</span><p>Konsistensi hasil K-Means antar 5 seed berbeda.</p></div>
    </div>
    <div class="note">Pada teks ulasan yang pendek, silhouette umumnya kecil. Karena itu keputusan tidak bergantung pada satu metrik saja.</div>
    """, unsafe_allow_html=True)

    # --- F1. Pemilihan k
    st.markdown('<div class="sub-title">Pemilihan jumlah cluster (k)</div>'
                f'<div class="note">K-Means dicoba untuk k = 2–12. Dipilih k terkecil ≥ 3 dengan cluster terbesar ≤ 40% '
                f'dokumen, yaitu <b style="color:{CYAN}">k = {K}</b> (garis putus-putus).</div>', unsafe_allow_html=True)
    ek = evaluasi['k'].reset_index()
    metrik_k = ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Coherence NPMI', 'Stabilitas (ARI)', 'Cluster terbesar (%)']
    panjang = ek.melt(id_vars='k', value_vars=[m for m in metrik_k if m in ek], var_name='Metrik', value_name='Nilai')
    dasar_k = alt.Chart(panjang)
    garis_k = dasar_k.mark_line(color=BLUE, strokeWidth=2.5, point=alt.OverlayMarkDef(color=CYAN, size=40)).encode(
        x=alt.X('k:O', title='k', axis=alt.Axis(labelAngle=0)), y=alt.Y('Nilai:Q', title=None, scale=alt.Scale(zero=False)),
        tooltip=['Metrik', 'k', alt.Tooltip('Nilai:Q', format='.3f')])
    aturan = dasar_k.transform_filter(f'datum.k == {K}').mark_rule(color=GREEN, strokeDash=[5, 4], strokeWidth=1.5).encode(x='k:O')
    grafik_k = alt.layer(garis_k, aturan).properties(width=300, height=170).facet(
        facet=alt.Facet('Metrik:N', sort=metrik_k, title=None), columns=3).resolve_scale(y='independent')
    st.altair_chart(grafik_k, width='content')
    with st.expander('Tabel lengkap pemilihan k'):
        st.dataframe(evaluasi['k'].round(3), width='stretch')


    def grafik_perbandingan(df, judul_sumbu, sorot):
        """Small multiples batang horizontal: satu panel per metrik (skala tiap metrik berbeda)."""
        metrik = [m for m in ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Coherence NPMI',
                              'Stabilitas (ARI)', 'Cluster terbesar (%)'] if m in df.columns]
        d = df[metrik].reset_index().rename(columns={df.index.name or 'index': judul_sumbu})
        d = d.melt(id_vars=judul_sumbu, var_name='Metrik', value_name='Nilai')
        d['dipilih'] = d[judul_sumbu] == sorot
        dasar = alt.Chart(d).encode(
            y=alt.Y(f'{judul_sumbu}:N', title=None, sort=list(df.index), axis=alt.Axis(labelLimit=200, labelColor=TEXT, ticks=False)),
            x=alt.X('Nilai:Q', title=None))
        batang = dasar.mark_bar(cornerRadiusEnd=4, height=14).encode(
            color=alt.condition('datum.dipilih', alt.value(CYAN), alt.value('#2F5D9A')),
            tooltip=[judul_sumbu, 'Metrik', alt.Tooltip('Nilai:Q', format='.3f')])
        label = dasar.mark_text(align='left', dx=4, color=MUTED, fontSize=10, font=MONO).encode(
            text=alt.Text('Nilai:Q', format='.3f'))
        return (batang + label).properties(width=270, height=len(df) * 26 + 10).facet(
            facet=alt.Facet('Metrik:N', sort=metrik, title=None), columns=3).resolve_scale(x='independent')


    # --- F2. Perbandingan algoritma
    st.markdown('<div class="sub-title">Perbandingan algoritma</div>'
                f'<div class="note">Ketiga algoritma memakai k = {K}. Silhouette, Davies-Bouldin, dan Calinski-Harabasz dihitung '
                'di ruang LSA yang dioptimasi K-Means, sehingga cenderung menguntungkan K-Means. Coherence NPMI dan ukuran '
                'cluster terbesar lebih adil untuk membandingkan. Batang cyan = algoritma terpilih.</div>', unsafe_allow_html=True)
    st.altair_chart(grafik_perbandingan(evaluasi['algoritma'], 'Algoritma', model['algoritma']), width='content')

    # --- F3. Perbandingan skenario
    st.markdown('<div class="sub-title">Perbandingan skenario preprocessing & representasi</div>'
                f'<div class="note">K-Means k = {K} pada setiap representasi. Nilai antar skenario hanya indikasi, karena ruang '
                'fitur dan kosakatanya berbeda. Batang cyan = representasi utama (TF-IDF unigram + bigram).</div>',
                unsafe_allow_html=True)
    st.altair_chart(grafik_perbandingan(evaluasi['skenario'], 'Skenario', 'tfidf_unigram_bigram'), width='content')
    with st.expander('Tabel perbandingan algoritma & skenario'):
        st.dataframe(evaluasi['algoritma'].round(3), width='stretch')
        st.dataframe(evaluasi['skenario'].round(3), width='stretch')

    # --- F4. Cluster vs Aspect
    st.markdown('<div class="sub-title">Analisis tambahan: cluster vs Aspect bawaan dataset</div>'
                '<div class="note">Persentase ulasan di tiap cluster yang memiliki Aspect tersebut (satu ulasan bisa punya '
                'lebih dari satu Aspect). Aspect tidak dipakai saat clustering; hanya pembanding setelahnya.</div>',
                unsafe_allow_html=True)
    asp = evaluasi['aspect'].reset_index().melt(id_vars=evaluasi['aspect'].index.name or 'index',
                                                 var_name='Aspect', value_name='Persen')
    asp = asp.rename(columns={evaluasi['aspect'].index.name or 'index': 'Cluster'})
    panas = alt.Chart(asp).encode(
        x=alt.X('Aspect:N', title=None, axis=alt.Axis(labelAngle=0, labelColor=TEXT, orient='top', ticks=False, domain=False)),
        y=alt.Y('Cluster:N', title=None, axis=alt.Axis(labelLimit=360, labelColor=TEXT, ticks=False, domain=False)))
    kotak = panas.mark_rect(cornerRadius=4, stroke=BG, strokeWidth=3).encode(
        color=alt.Color('Persen:Q', scale=alt.Scale(range=['#0F1C33', '#0E4A8A', BLUE, CYAN]), legend=None),
        tooltip=['Cluster', 'Aspect', alt.Tooltip('Persen:Q', format='.1f')])
    angka = panas.mark_text(font=MONO, fontSize=12).encode(
        text=alt.Text('Persen:Q', format='.1f'),
        color=alt.condition('datum.Persen > 60', alt.value(BG), alt.value(TEXT)))
    st.altair_chart((kotak + angka).properties(height=len(evaluasi['aspect']) * 44 + 30), width='stretch')


    # ===========================================================================
    # G. FOOTER
    # ===========================================================================
    st.markdown(f"""
    <div class="footer">
      <div><b>Final Project — Text Mining</b><br>Program Studi Sains Data, Departemen Statistika, ITS<br>Kelompok 9</div>
      <div style="text-align:right">Dataset: <a href="https://zenodo.org/records/17982361" target="_blank">Roblox App Reviews
      for Aspect-Based Sentiment Analysis (Zenodo)</a><br>Lisensi data: CC BY 4.0 ·
      Model: TF-IDF + LSA ({n_komponen}) + {escape(model['algoritma'])} (k = {K})</div>
    </div>
    """, unsafe_allow_html=True)
