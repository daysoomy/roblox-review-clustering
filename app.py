"""ROBLOX REVIEW INTELLIGENCE — dashboard Streamlit Final Project Text Mining (Kelompok 9).

Tema: "blocky world" terang (krem, hijau rumput, cokelat tanah, biru langit) dengan font pixel.
Semua gambar pixel-art dibuat dengan kode (SVG) di file ini — bukan aset game mana pun.

Navigasi (tab): 01 Overview · 02 Cluster Insights · 03 Prediction Lab · 04 Evaluation.

Jalankan:  streamlit run app.py
"""
from html import escape
from pathlib import Path
from string import Template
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
FONT_JUDUL = 'Pixelify Sans'    # judul, nama cluster, angka besar (font pixel)
FONT_TEKS = 'Inter'             # teks biasa, label widget
FONT_MONO = 'Space Mono'        # label kecil berhuruf kapital
# Ketebalan yang diminta dari Google Fonts. Jika sebuah font hanya punya satu ketebalan
# (mis. 'Press Start 2P' hanya 400), ubah menjadi '400' agar font tetap termuat.
BOBOT = {FONT_JUDUL: '500;600;700', FONT_TEKS: '400;500;600;700', FONT_MONO: '400;700'}


def url_google_font(nama, bobot):
    return f"https://fonts.googleapis.com/css2?family={nama.replace(' ', '+')}:wght@{bobot}&display=swap"


IMPORT_FONT = '\n'.join(f"@import url('{url_google_font(f, BOBOT[f])}');" for f in dict.fromkeys(BOBOT))
CSS_JUDUL = f"'{FONT_JUDUL}', 'Inter', sans-serif"
CSS_TEKS = f"'{FONT_TEKS}', 'Segoe UI', Helvetica, Arial, sans-serif"
CSS_MONO = f"'{FONT_MONO}', Consolas, Menlo, monospace"

# ===========================================================================
# WARNA — palet "blocky world"
# ===========================================================================
HIJAU, HIJAU_TUA, COKELAT = '#6BAF5D', '#3E7B39', '#B57A4E'
KREM, KREM_TUA, LANGIT, PUTIH = '#F5E6D3', '#EADBC6', '#A7D8FF', '#FFFCF7'
TEKS, TEKS_2, GARIS = '#2B2620', '#6E6458', 'rgba(120, 90, 60, 0.16)'
LATAR = '#F7F1E8'
AKSEN_CLUSTER = ['#6BAF5D', '#B57A4E', '#4A90C8', '#E0A33A', '#3E7B39', '#3A9E8F']
MONO = CSS_MONO.replace("'", '')   # untuk grafik Altair
RIBU_LABEL = "replace(format(datum.value, ','), /,/g, '.')"   # 1,000 -> 1.000

st.set_page_config(page_title='Roblox Review Intelligence', page_icon='🧱', layout='wide',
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
# Ikon pixel & tema pemandangan untuk kartu tiap cluster (dekorasi saja)
GAYA_CLUSTER = {
    'Item hilang & Robux tidak dikembalikan': ('koin', 'senja'),
    'Bug & permintaan perbaikan': ('kumbang', 'hijau'),
    'Lag & performa': ('petir', 'salju'),
    'Pujian: seru & mabar': ('bintang', 'sakura'),
    'Pujian: bagus & banyak map': ('hati', 'danau'),
    'Campuran: akun, login, update & lainnya': ('chat', 'gugur'),
}


# ===========================================================================
# 2. PIXEL-ART (SVG dibuat dari kode)
# ===========================================================================
TEMA_PIXEL = {
    'hijau':  dict(langit=('#9FD3FF', '#E9F6FF'), rumput=('#6BAF5D', '#86C46F'), tanah=('#B57A4E', '#946039'),
                   daun=('#4E9A45', '#6BAF5D'), batang='#7A4E2D', gunung='#9DB8C9', salju='#FFFFFF', air='#6EC3F2'),
    'salju':  dict(langit=('#B9DDF7', '#F2F8FD'), rumput=('#F4F8FB', '#DDE8F0'), tanah=('#8E7C6B', '#6F604F'),
                   daun=('#2F6B3A', '#3F8048'), batang='#5C3E26', gunung='#A9BDCC', salju='#FFFFFF', air='#8FD0F2'),
    'sakura': dict(langit=('#A9D8FF', '#F3FAFF'), rumput=('#7CBF63', '#95CF78'), tanah=('#B57A4E', '#946039'),
                   daun=('#F2A7C3', '#F7C6D8'), batang='#7A4E2D', gunung='#B5C7D6', salju='#FFFFFF', air='#7CCBF0'),
    'senja':  dict(langit=('#FFC98F', '#FFF0DC'), rumput=('#7FB069', '#98C47E'), tanah=('#B57A4E', '#8F5B36'),
                   daun=('#4E9A45', '#6BAF5D'), batang='#6E4527', gunung='#C79A86', salju='#FFF4E8', air='#79BEE8'),
    'danau':  dict(langit=('#9FD3FF', '#EEF8FF'), rumput=('#6BAF5D', '#86C46F'), tanah=('#B57A4E', '#946039'),
                   daun=('#3E7B39', '#5A9E4C'), batang='#7A4E2D', gunung='#93AFC2', salju='#FFFFFF', air='#5DB7EE'),
    'gugur':  dict(langit=('#B4DBF5', '#F4F9FD'), rumput=('#9DBF5A', '#B4CD6B'), tanah=('#B57A4E', '#946039'),
                   daun=('#E0A33A', '#D9772E'), batang='#6E4527', gunung='#A9B9C4', salju='#FFFFFF', air='#7CC2EC'),
}


def _rle_rects(grid, sel):
    """Ubah grid warna menjadi <rect>, menggabungkan piksel sewarna yang berderet (agar SVG kecil)."""
    out = []
    for y, baris in enumerate(grid):
        x, n = 0, len(baris)
        while x < n:
            c = baris[x]
            if c is None:
                x += 1
                continue
            x2 = x
            while x2 + 1 < n and baris[x2 + 1] == c:
                x2 += 1
            out.append(f'<rect x="{x * sel}" y="{y * sel}" width="{(x2 - x + 1) * sel}" height="{sel}" fill="{c}"/>')
            x = x2 + 1
    return ''.join(out)


@st.cache_data
def pemandangan(w=64, h=36, seed=1, tema='hijau', gunung=True, air=False, pohon=5, awan=3, fit='slice'):
    """Pemandangan pixel-art: langit, awan, gunung, bukit rumput-tanah, pohon, bunga, dan air."""
    rng = np.random.default_rng(seed)
    P = TEMA_PIXEL[tema]
    g = [[None] * w for _ in range(h)]
    # gunung berundak di kejauhan
    if gunung:
        puncak = [(int(rng.integers(0, w)), int(rng.integers(h // 6, h // 3))) for _ in range(3)]
        for x in range(w):
            top = min(py + int(abs(x - px) * 0.75) for px, py in puncak)
            for y in range(max(top, 0), h):
                g[y][x] = P['salju'] if y < top + 2 and top < h * 0.35 else P['gunung']
    # bukit
    dasar = int(h * 0.62)
    tinggi = [dasar + int(round(2.4 * np.sin(x / 7 + seed) + 1.4 * np.sin(x / 3.1 + seed * 2))) for x in range(w)]
    muka_air = dasar + 1
    for x in range(w):
        t = tinggi[x]
        if air and t > muka_air:
            for y in range(muka_air, t):
                g[y][x] = P['air'] if (x + y) % 7 else '#FFFFFF'
        for y in range(t, h):
            if y == t:
                g[y][x] = P['rumput'][1] if rng.random() < .3 else P['rumput'][0]
            elif y == t + 1:
                g[y][x] = P['rumput'][0] if rng.random() < .5 else P['tanah'][0]
            else:
                g[y][x] = P['tanah'][1] if rng.random() < .22 else P['tanah'][0]
    # pohon
    posisi, coba = [], 0
    while len(posisi) < pohon and coba < 200:
        coba += 1
        x = int(rng.integers(3, w - 3))
        if all(abs(x - p) >= 7 for p in posisi) and not (air and tinggi[x] > muka_air):
            posisi.append(x)
    for x in posisi:
        t = tinggi[x]
        for y in range(t - 3, t):
            if 0 <= y < h:
                g[y][x] = P['batang']
        for dy, lebar in [(4, 5), (5, 5), (6, 5), (7, 3)]:
            y = t - dy
            for dx in range(-(lebar // 2), lebar // 2 + 1):
                if 0 <= y < h and 0 <= x + dx < w:
                    g[y][x + dx] = P['daun'][1] if rng.random() < .3 else P['daun'][0]
    # bunga
    for x in range(w):
        t = tinggi[x]
        if g[t - 1][x] is None and not (air and t > muka_air) and rng.random() < .08:
            g[t - 1][x] = '#FFFFFF' if rng.random() < .5 else '#F6D55C'
    # awan
    for _ in range(awan):
        cx, cy = int(rng.integers(2, w - 12)), int(rng.integers(1, max(2, h // 5)))
        for dy, (dx0, lebar) in enumerate([(2, 4), (0, 9), (-1, 11)]):
            for dx in range(dx0, dx0 + lebar):
                if 0 <= cy + dy < h and 0 <= cx + dx < w and g[cy + dy][cx + dx] is None:
                    g[cy + dy][cx + dx] = '#E4EFF8' if dy == 2 else '#FFFFFF'
    sel = 10
    gid = f'lg{seed}{tema}'
    return (f'<svg viewBox="0 0 {w * sel} {h * sel}" preserveAspectRatio="xMidYMid {fit}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">'
            f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{P["langit"][0]}"/>'
            f'<stop offset="1" stop-color="{P["langit"][1]}"/></linearGradient></defs>'
            f'<rect width="{w * sel}" height="{h * sel}" fill="url(#{gid})"/>{_rle_rects(g, sel)}</svg>')


IKON_PIXEL = {   # pola 8x8; huruf = warna
    'koin':   (["..cccc..", ".cbbbbc.", "cbbabbbc", "cbbabbbc", "cbbabbbc", "cbbabbbc", ".cbbbbc.", "..cccc.."],
               {'a': '#B5792A', 'b': '#F6D55C', 'c': '#E0A33A'}),
    'kumbang': (["k......k", ".k.gg.k.", "..gggg..", "kggggggk", "..gkkg..", "kggggggk", "..gggg..", ".k....k."],
                {'g': '#3E7B39', 'k': '#2B2620'}),
    'petir':  (["....yy..", "...yy...", "..yy....", ".yyyyyy.", "....yy..", "...yy...", "..yy....", ".y......"],
               {'y': '#E0A33A'}),
    'bintang': (["...yy...", "...yy...", "yyyyyyyy", ".yyyyyy.", "..yyyy..", ".yyyyyy.", ".yy..yy.", "y......y"],
                {'y': '#F2B632'}),
    'hati':   ([".rr..rr.", "rrrrrrrr", "rrwrrrrr", "rrrrrrrr", ".rrrrrr.", "..rrrr..", "...rr...", "........"],
               {'r': '#E05A5A', 'w': '#FFFFFF'}),
    'chat':   (["bbbbbbbb", "bbbbbbbb", "bwbbwbbw", "bbbbbbbb", "bbbbbbbb", "bb......", "b.......", "........"],
               {'b': '#4A90C8', 'w': '#FFFFFF'}),
    'blok':   (["gggggggg", "gGgggGgg", "gddgdgdd", "dddddddd", "ddDdddDd", "dddddddd", "dDddddDd", "dddddddd"],
               {'g': '#6BAF5D', 'G': '#86C46F', 'd': '#B57A4E', 'D': '#946039'}),
}


def ikon_pixel(nama, ukuran=28):
    pola, warna = IKON_PIXEL[nama]
    grid = [[warna.get(ch) for ch in baris] for baris in pola]
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 8 8" shape-rendering="crispEdges" '
            f'xmlns="http://www.w3.org/2000/svg">{_rle_rects(grid, 1)}</svg>')


def strip_rumput(n=64):
    """Deretan blok rumput untuk batas atas footer."""
    pola, warna = IKON_PIXEL['blok']
    blok = ''.join(f'<rect x="{x}" y="{y}" width="1" height="1" fill="{warna[ch]}"/>'
                   for y, baris in enumerate(pola[:4]) for x, ch in enumerate(baris))
    isi = ''.join(f'<g transform="translate({i * 8} 0)">{blok}</g>' for i in range(n))
    return (f'<svg viewBox="0 0 {n * 8} 4" preserveAspectRatio="none" shape-rendering="crispEdges" '
            f'xmlns="http://www.w3.org/2000/svg" width="100%" height="22">{isi}</svg>')


def gambar_hero():
    """Jika ada assets/hero.jpg|png (mis. ilustrasi milik kelompok), pakai sebagai gambar hero."""
    for nama in ['hero.jpg', 'hero.jpeg', 'hero.png', 'hero.webp']:
        p = ASSET_DIR / nama
        if p.exists():
            mime = 'png' if p.suffix == '.png' else ('webp' if p.suffix == '.webp' else 'jpeg')
            return f'<img src="data:image/{mime};base64,{base64.b64encode(p.read_bytes()).decode()}" alt="">'
    return None


# ===========================================================================
# 3. GAYA VISUAL (CSS)
#    CSS ditulis di string BIASA (bukan f-string), jadi kurung kurawal CSS ditulis normal { }.
#    Nilai dari Python dimasukkan lewat placeholder $nama (string.Template).
# ===========================================================================
CSS = Template("""
<style>
$import_font

html, body, .stMarkdown, p, label, input, textarea, [data-testid="stWidgetLabel"] { font-family: $teks; }
[data-testid="stMarkdownContainer"] div, [data-testid="stMarkdownContainer"] span { font-family: $teks; }
[data-testid="stIconMaterial"], [class*="material-symbols"] { font-family: 'Material Symbols Rounded' !important; }
[data-testid="stAppViewContainer"] { background: linear-gradient(180deg, #D6ECFF 0px, #EAF5FF 220px, $latar 640px); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a { display: none !important; }
.block-container { max-width: 1180px; padding-top: 1rem; padding-bottom: 2rem; }
h1, h2, h3, h4 { font-family: $judul !important; color: $tk; }

/* ---------- KERANGKA HALAMAN (seperti kartu besar di contoh) ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  background: $putih; border: 1px solid $garis; border-radius: 22px; padding: 14px 22px;
  box-shadow: 0 10px 30px rgba(90, 120, 150, .12); }
.brand { display: flex; align-items: center; gap: 10px; font-family: $judul; font-weight: 700; font-size: 1.25rem; color: $tk; }
.brand small { display: block; font-family: $mono; font-size: .62rem; letter-spacing: .18em; color: $tk2; font-weight: 400; }
.pill { font-family: $teks; font-weight: 600; font-size: .85rem; color: #fff; background: $hijau; border-radius: 999px;
  padding: 8px 16px; box-shadow: 0 4px 0 $hijau_tua; white-space: nowrap; }

/* ---------- TAB = MENU NAVIGASI ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 6px; background: $putih; border: 1px solid $garis;
  border-radius: 999px; padding: 6px; margin: 14px auto 4px; width: fit-content; max-width: 100%; overflow-x: auto; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] button[role="tab"] { border-radius: 999px; padding: 8px 18px; color: $tk2; background: transparent; }
[data-testid="stTabs"] button[role="tab"] p { font-family: $teks; font-weight: 600; font-size: .9rem; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { background: $hijau; box-shadow: 0 3px 0 $hijau_tua; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p { color: #fff; }
[data-testid="stTabs"] button[role="tab"]:hover p { color: $tk; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]:hover p { color: #fff; }

/* ---------- HERO ---------- */
.hero { position: relative; overflow: hidden; background: $putih; border: 1px solid $garis; border-radius: 28px;
  min-height: 430px; box-shadow: 0 16px 40px rgba(90, 120, 150, .14); }
.hero-scene { position: absolute; top: 0; right: 0; bottom: 0; width: 64%;
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 34%); mask-image: linear-gradient(90deg, transparent 0%, #000 34%); }
.hero-scene img { width: 100%; height: 100%; object-fit: cover; }
.hero-body { position: relative; z-index: 2; padding: 52px 48px; max-width: 540px; }
.kicker { font-family: $mono; font-size: .72rem; letter-spacing: .26em; color: $tk; text-transform: uppercase; }
.hero h1 { font-size: clamp(2.6rem, 6vw, 4.4rem); line-height: .98; margin: 16px 0 14px; padding: 0; color: $tk; font-weight: 700; }
.hero h1 .hl { color: $hijau; }
.hero-sub { font-family: $judul; font-size: 1.15rem; color: $tk; margin-bottom: 10px; }
.hero-desc { color: $tk2; line-height: 1.65; font-size: .95rem; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
.badge { font-family: $mono; font-size: .7rem; letter-spacing: .12em; color: $hijau_tua; background: #EEF6EA;
  border: 1.5px solid $hijau; border-radius: 10px; padding: 6px 12px; }

/* ---------- JUDUL BAGIAN ---------- */
.sec { margin: 54px 0 20px; }
.sec .kicker { color: $tk2; }
.sec h2 { font-size: clamp(1.7rem, 3.4vw, 2.3rem); margin: 6px 0; padding: 0; font-weight: 700; }
.sec p { color: $tk2; margin: 0; max-width: 760px; line-height: 1.6; }
.sec-tengah { text-align: center; margin: 54px 0 22px; display: flex; align-items: center; gap: 18px; }
.sec-tengah::before, .sec-tengah::after { content: ''; flex: 1; height: 1px; background: $garis; }
.sec-tengah span { font-family: $mono; letter-spacing: .32em; font-size: .78rem; color: $tk; font-weight: 700; }

/* ---------- ABOUT + KPI ---------- */
.about { display: grid; grid-template-columns: 1.05fr 1fr; gap: 34px; align-items: center; }
.about-img { position: relative; }
.frame { border-radius: 22px; overflow: hidden; border: 5px solid #fff; box-shadow: 0 14px 34px rgba(90, 80, 60, .18); }
.frame-besar { height: 250px; }
.frame-kecil { position: absolute; right: -14px; bottom: -26px; width: 132px; background: #fff; padding: 12px;
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; justify-items: center; border-radius: 18px; }
.about-teks { border-left: 1px solid $garis; padding-left: 30px; }
.about-teks h2 { font-size: clamp(1.7rem, 3vw, 2.2rem); margin: 8px 0 10px; padding: 0; }
.about-teks p { color: $tk2; line-height: 1.65; }
.kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-top: 18px; }
.kpi { background: $putih; border: 1px solid $garis; border-radius: 16px; padding: 14px 16px; box-shadow: 0 4px 0 $krem_tua; }
.kpi b { display: block; font-family: $judul; font-size: 1.9rem; color: $tk; line-height: 1.05; }
.kpi span { font-size: .82rem; color: $tk2; }
.kpi i { display: block; font-style: normal; font-family: $mono; font-size: .64rem; letter-spacing: .1em; color: $hijau_tua; margin-top: 4px; }

/* ---------- KUTIPAN + BANNER ---------- */
.banner { position: relative; overflow: hidden; border-radius: 26px; min-height: 230px; margin-top: 40px;
  background: $putih; border: 1px solid $garis; }
.banner-scene { position: absolute; inset: 0 0 0 30%;
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 30%); mask-image: linear-gradient(90deg, transparent 0%, #000 30%); }
.banner-quote { position: relative; z-index: 2; padding: 46px 40px; max-width: 420px; font-family: $judul; font-size: 1.75rem;
  line-height: 1.25; color: $tk; }
.banner-quote .q { color: $hijau; font-size: 2.6rem; line-height: .5; display: block; margin-bottom: 10px; }
.banner-quote small { display: block; font-family: $teks; font-size: .85rem; color: $tk2; margin-top: 12px; line-height: 1.5; }

/* ---------- KARTU CLUSTER ---------- */
.cgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }
.ccard { background: $putih; border: 1px solid $garis; border-radius: 22px; overflow: hidden;
  box-shadow: 0 6px 0 $krem_tua, 0 14px 30px rgba(90, 80, 60, .10); }
.ctile { position: relative; height: 128px; }
.ctile .ikon { position: absolute; left: 14px; bottom: -22px; width: 52px; height: 52px; background: #fff; border-radius: 14px;
  display: grid; place-items: center; box-shadow: 0 6px 14px rgba(0, 0, 0, .12); border: 2px solid var(--acc); }
.ctile .no { position: absolute; right: 12px; top: 12px; font-family: $mono; font-weight: 700; font-size: .75rem; color: #fff;
  background: var(--acc); border-radius: 8px; padding: 3px 9px; }
.cbody { padding: 32px 20px 20px; }
.cname { font-family: $judul; font-weight: 700; font-size: 1.28rem; color: $tk; line-height: 1.2; }
.cstats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 14px 0; background: #FBF5EC;
  border-radius: 12px; padding: 10px 8px; }
.cstat { text-align: center; }
.cstat b { display: block; font-family: $judul; font-size: 1.15rem; color: $tk; }
.cstat span { font-size: .68rem; color: $tk2; }
.cinterp { color: #4A4239; font-size: .9rem; line-height: 1.55; margin-bottom: 12px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.chip { font-size: .76rem; color: $tk; background: #F3ECE1; border: 1px solid $garis; border-radius: 8px; padding: 3px 9px; }
.quote { font-size: .84rem; color: $tk2; border-left: 3px solid var(--acc); padding: 3px 0 3px 12px; margin: 8px 0;
  line-height: 1.5; font-style: italic; }
.mini-lab { font-family: $mono; font-size: .66rem; letter-spacing: .18em; color: $tk2; margin: 4px 0 6px; text-transform: uppercase; }

/* ---------- HASIL PREDIKSI ---------- */
.result { background: $putih; border: 2px solid $hijau; border-radius: 22px; padding: 22px; box-shadow: 0 6px 0 $hijau_tua; }
.result-head { display: flex; align-items: center; gap: 14px; }
.result-no { font-family: $mono; color: $hijau_tua; letter-spacing: .14em; font-size: .74rem; font-weight: 700; }
.result-name { font-family: $judul; font-size: 1.6rem; font-weight: 700; color: $tk; margin: 2px 0 0; line-height: 1.15; }
.mono { font-family: $mono; font-size: .85rem; color: $hijau_tua; background: #EEF6EA; border: 1px dashed $hijau;
  border-radius: 10px; padding: 8px 12px; word-break: break-word; }
.warn { color: #A0611C; background: #FFF3DF; border-radius: 10px; padding: 8px 12px; font-size: .85rem; margin-top: 10px; }
.placeholder { border: 2px dashed $garis; border-radius: 22px; padding: 44px 24px; text-align: center; color: $tk2; background: $putih; }

/* ---------- PANDUAN METRIK ---------- */
.mgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 8px; }
.mcard { background: $putih; border: 1px solid $garis; border-radius: 16px; padding: 14px 16px; box-shadow: 0 4px 0 $krem_tua; }
.mcard b { font-family: $judul; color: $tk; font-size: 1.05rem; }
.mcard .dir { display: block; margin-top: 3px; font-family: $mono; font-size: .66rem; color: $hijau_tua; letter-spacing: .08em; font-weight: 700; }
.mcard p { color: $tk2; font-size: .82rem; margin: 6px 0 0; line-height: 1.45; }
.note { color: $tk2; font-size: .86rem; line-height: 1.55; }
.sub-title { font-family: $judul; font-size: 1.3rem; font-weight: 700; color: $tk; margin: 30px 0 4px; }

/* ---------- FOOTER ---------- */
.footer-wrap { margin-top: 64px; }
.footer { background: $putih; border: 1px solid $garis; border-top: none; border-radius: 0 0 26px 26px; padding: 26px 30px;
  display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: 24px; }
.footer .mini-lab { color: $tk; font-weight: 700; }
.footer div { color: $tk2; font-size: .86rem; line-height: 1.6; }
.footer b { color: $tk; font-family: $judul; font-size: 1.05rem; }
.footer a { color: $hijau_tua; font-weight: 600; text-decoration: none; }
.swatches { display: flex; gap: 6px; margin-top: 8px; }
.swatches span { width: 26px; height: 26px; border-radius: 7px; border: 1px solid $garis; }

/* ---------- WIDGET STREAMLIT ---------- */
.stButton > button, .stDownloadButton > button { border-radius: 999px; font-weight: 600; border: 1.5px solid $hijau; color: $hijau_tua; }
.stButton > button[kind="primary"] { background: $hijau; color: #fff; border: none; box-shadow: 0 4px 0 $hijau_tua; }
.stButton > button[kind="primary"]:hover { background: #5FA052; color: #fff; }
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input { background: #fff; border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 2px dashed rgba(107, 175, 93, .55); border-radius: 16px; }
[data-testid="stDataFrame"] { border: 1px solid $garis; border-radius: 12px; }
[data-testid="stExpander"] details { background: $putih; border-radius: 14px; }

@media (max-width: 900px) {
  .hero-scene { width: 100%; opacity: .35; -webkit-mask-image: none; mask-image: none; }
  .hero-body { padding: 34px 22px; }
  .about { grid-template-columns: 1fr; }
  .about-teks { border-left: none; padding-left: 0; }
  .frame-kecil { right: 8px; }
  .banner-scene { inset: 0; opacity: .35; -webkit-mask-image: none; mask-image: none; }
  .footer { grid-template-columns: 1fr; }
}
</style>
""").substitute(import_font=IMPORT_FONT, judul=CSS_JUDUL, teks=CSS_TEKS, mono=CSS_MONO, latar=LATAR,
                hijau=HIJAU, hijau_tua=HIJAU_TUA, putih=PUTIH, krem_tua=KREM_TUA, tk=TEKS, tk2=TEKS_2, garis=GARIS)
st.markdown(CSS, unsafe_allow_html=True)


def tema_altair():
    return {'config': {
        'background': 'transparent', 'view': {'stroke': 'transparent'},
        'font': CSS_TEKS.replace("'", ''),
        'axis': {'labelColor': TEKS_2, 'titleColor': TEKS_2, 'gridColor': '#ECE3D6', 'domainColor': '#D9CCBA',
                 'tickColor': '#D9CCBA', 'labelFontSize': 12, 'titleFontSize': 12, 'titleFontWeight': 500},
        'legend': {'labelColor': TEKS_2, 'titleColor': TEKS_2, 'labelFontSize': 12},
        'header': {'labelColor': TEKS, 'labelFontSize': 14, 'labelFont': CSS_JUDUL.replace("'", ''), 'title': None},
        'title': {'color': TEKS, 'font': CSS_JUDUL.replace("'", ''), 'fontSize': 14, 'anchor': 'start'},
    }}


alt.theme.register('blocky_light', enable=True)(tema_altair)


def ribu(n):
    """Format ribuan ala Indonesia: 7364 -> 7.364"""
    return f'{int(n):,}'.replace(',', '.')


def section(kicker, judul, deskripsi):
    st.markdown(f'<div class="sec"><div class="kicker">{kicker}</div><h2>{judul}</h2><p>{deskripsi}</p></div>',
                unsafe_allow_html=True)


def section_tengah(teks):
    st.markdown(f'<div class="sec-tengah"><span>{teks}</span></div>', unsafe_allow_html=True)


# ===========================================================================
# 4. TOP BAR + NAVIGASI
# ===========================================================================
st.markdown(f"""
<div class="topbar">
  <div class="brand">{ikon_pixel('blok', 34)}<div>Roblox Review Intelligence<small>TEXT MINING · FINAL PROJECT</small></div></div>
  <span class="pill">Kelompok 9 · Sains Data ITS</span>
</div>""", unsafe_allow_html=True)

tab_overview, tab_clusters, tab_prediction, tab_evaluation = st.tabs([
    '01  Overview', '02  Cluster Insights', '03  Prediction Lab', '04  Evaluation'])

dist = ringkasan[['cluster', 'nama_cluster', 'jumlah', 'rating_rata2', 'persen_rating_1_2']].copy()
dist['persen'] = 100 * dist['jumlah'] / dist['jumlah'].sum()
dist['label'] = dist['cluster'].astype(str) + ' · ' + dist['nama_cluster']
dist['kode'] = 'C' + dist['cluster'].astype(str)
dist['teks'] = dist.apply(lambda r: f"{ribu(r.jumlah)}  ({r.persen:.1f}%)", axis=1)
urutan = dist.sort_values('jumlah', ascending=False)['label'].tolist()
urutan_kode = dist.sort_values('jumlah', ascending=False)['kode'].tolist()
SKALA_CLUSTER = alt.Scale(domain=list(range(K)), range=AKSEN_CLUSTER)


# ===========================================================================
# TAB 1 — OVERVIEW: hero, tentang proyek + KPI, distribusi cluster, banner
# ===========================================================================
with tab_overview:
    scene = gambar_hero() or pemandangan(w=72, h=44, seed=7, tema='hijau', gunung=True, air=True, pohon=6, awan=4)
    st.markdown(f"""
    <div class="hero">
      <div class="hero-scene">{scene}</div>
      <div class="hero-body">
        <div class="kicker">Roblox Review Intelligence</div>
        <h1>Read.<br>Cluster.<br><span class="hl">Understand.</span></h1>
        <div class="hero-sub">Understanding Player Experience Through Unsupervised Learning</div>
        <div class="hero-desc">Ribuan ulasan pemain Roblox di Google Play dikelompokkan berdasarkan kemiripan isi,
        tanpa label, untuk menemukan topik pengalaman pemain: dari keluhan Robux dan bug hingga keseruan
        bermain bersama teman.</div>
        <div class="badges"><span class="badge">TEXT MINING</span><span class="badge">TF-IDF</span>
        <span class="badge">LSA</span><span class="badge">K-MEANS</span></div>
      </div>
    </div>""", unsafe_allow_html=True)

    ikon_mini = ''.join(ikon_pixel(GAYA_CLUSTER.get(NAMA[c], ('blok', ''))[0], 30) for c in range(K))
    st.markdown(f"""
    <div class="sec"></div>
    <div class="about">
      <div class="about-img">
        <div class="frame frame-besar">{pemandangan(w=56, h=26, seed=3, tema='senja', gunung=False, pohon=4, awan=2)}</div>
        <div class="frame frame-kecil">{ikon_mini}</div>
      </div>
      <div class="about-teks">
        <div class="kicker">Tentang Analisis</div>
        <h2>Membaca Suara Pemain, Satu Ulasan Sekali Waktu</h2>
        <p>Analisis Pengelompokan Ulasan Pengguna Aplikasi Roblox Menggunakan Pendekatan Text Clustering Berbasis
        TF-IDF dan Unsupervised Learning. Ulasan Google Play periode 5–18 Desember 2025 dibersihkan, diproses,
        lalu dikelompokkan tanpa label.</p>
        <div class="kpis">
          <div class="kpi"><b>{ribu(len(ulasan))}</b><span>Ulasan setelah preprocessing</span><i>{ribu(N_VALID)} TERKLASTER</i></div>
          <div class="kpi"><b>{K}</b><span>Jumlah cluster</span><i>{escape(model['algoritma']).upper()}</i></div>
          <div class="kpi"><b>{n_komponen}</b><span>Komponen LSA</span><i>TRUNCATED SVD + L2</i></div>
          <div class="kpi"><b>{n_algo} + {n_sken}</b><span>Algoritma + skenario</span><i>K-MEANS · WARD · NMF</i></div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    section_tengah('DISTRIBUSI CLUSTER')
    kiri, kanan = st.columns([1.65, 1], gap='large')
    with kiri:
        dasar = alt.Chart(dist).encode(
            y=alt.Y('label:N', sort=urutan, title=None, axis=alt.Axis(labelLimit=420, labelFontSize=13, labelColor=TEKS,
                                                                      labelPadding=10, ticks=False, domain=False)),
            x=alt.X('jumlah:Q', title='Jumlah ulasan', axis=alt.Axis(grid=True, tickCount=5, labelExpr=RIBU_LABEL),
                    scale=alt.Scale(domain=[0, dist['jumlah'].max() * 1.3])))
        batang = dasar.mark_bar(cornerRadiusEnd=8, height=26).encode(
            color=alt.Color('cluster:N', scale=SKALA_CLUSTER, legend=None),
            tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('jumlah:Q', title='Jumlah', format=','),
                     alt.Tooltip('persen:Q', title='Persentase (%)', format='.1f'),
                     alt.Tooltip('rating_rata2:Q', title='Rating rata-rata', format='.2f')])
        teks = dasar.mark_text(align='left', dx=8, color=TEKS, fontSize=12, font=MONO).encode(text='teks:N')
        st.altair_chart((batang + teks).properties(height=K * 52 + 20), width='stretch')
    with kanan:
        rating = alt.Chart(dist).mark_square(size=230, opacity=1, stroke='#fff', strokeWidth=2).encode(
            x=alt.X('rating_rata2:Q', title='Rating rata-rata (1–5)', scale=alt.Scale(domain=[1, 5])),
            y=alt.Y('kode:N', sort=urutan_kode, title=None,
                    axis=alt.Axis(labelColor=TEKS, labelFont=MONO, ticks=False, domain=False, labelPadding=8)),
            color=alt.Color('cluster:N', scale=SKALA_CLUSTER, legend=None),
            tooltip=[alt.Tooltip('nama_cluster:N', title='Cluster'), alt.Tooltip('rating_rata2:Q', title='Rating', format='.2f'),
                     alt.Tooltip('persen_rating_1_2:Q', title='Rating 1–2 (%)', format='.1f')])
        garis = alt.Chart(dist.assign(awal=1.0)).mark_rule(color='#D9CCBA', strokeWidth=3).encode(
            x='awal:Q', x2='rating_rata2:Q', y=alt.Y('kode:N', sort=urutan_kode))
        nilai = rating.mark_text(dy=-17, color=TEKS, fontSize=11, font=MONO).encode(
            text=alt.Text('rating_rata2:Q', format='.2f'))
        st.altair_chart((garis + rating + nilai).properties(height=K * 52 + 20), width='stretch')
    st.markdown('<div class="note">Kiri: jumlah ulasan dan persentase. Kanan: rata-rata rating bintang tiap cluster '
                '(C = nomor cluster). Rating berasal dari ulasan asli, bukan input model.</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="banner">
      <div class="banner-scene">{pemandangan(w=96, h=26, seed=11, tema='hijau', gunung=True, pohon=7, awan=3)}</div>
      <div class="banner-quote"><span class="q">“</span>Setiap ulasan adalah satu blok cerita pemain.
        <small>Disusun bersama, blok-blok itu membentuk peta pengalaman pemain Roblox.</small></div>
    </div>""", unsafe_allow_html=True)


# ===========================================================================
# TAB 2 — CLUSTER INSIGHTS: kartu enam cluster + penjelajah ulasan
# ===========================================================================
with tab_clusters:
    section('Cluster Intelligence', 'Eksplorasi Enam Cluster',
            'Kata kunci = rata-rata bobot TF-IDF tertinggi di cluster. Contoh ulasan = ulasan asli yang paling dekat '
            'ke pusat (centroid) cluster. Interpretasi disusun dari kata kunci dan contoh ulasan.')
    kartu = []
    for _, r in dist.sort_values('cluster').iterrows():
        c = int(r.cluster)
        acc = AKSEN_CLUSTER[c % len(AKSEN_CLUSTER)]
        ikon, tema = GAYA_CLUSTER.get(r.nama_cluster, ('blok', 'hijau'))
        tile = pemandangan(w=40, h=14, seed=20 + c, tema=tema, gunung=(c % 2 == 0), air=(tema == 'danau'), pohon=3, awan=2)
        chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[c][:8])
        quotes = ''.join(f'<div class="quote">“{escape(str(ulasan.at[i, "original_text"])[:170])}'
                         f'{"…" if len(str(ulasan.at[i, "original_text"])) > 170 else ""}”</div>' for i in WAKIL[c])
        interp = escape(INTERPRETASI.get(r.nama_cluster, 'Interpretasi belum ditulis untuk nama cluster ini.'))
        kartu.append(f"""
        <div class="ccard" style="--acc:{acc}">
          <div class="ctile">{tile}<div class="ikon">{ikon_pixel(ikon, 30)}</div><span class="no">C{c}</span></div>
          <div class="cbody">
            <div class="cname">{escape(r.nama_cluster)}</div>
            <div class="cstats">
              <div class="cstat"><b>{ribu(r.jumlah)}</b><span>ulasan</span></div>
              <div class="cstat"><b>{r.persen:.1f}%</b><span>dari total</span></div>
              <div class="cstat"><b>{r.rating_rata2:.2f}</b><span>rating</span></div>
              <div class="cstat"><b>{r.persen_rating_1_2:.0f}%</b><span>rating 1–2</span></div>
            </div>
            <div class="cinterp">{interp}</div>
            <div class="mini-lab">Kata kunci dominan</div><div class="chips">{chips}</div>
            <div class="mini-lab">Contoh ulasan</div>{quotes}
          </div>
        </div>""")
    st.markdown('<div class="cgrid">' + ''.join(kartu) + '</div>', unsafe_allow_html=True)

    section_tengah('JELAJAHI ULASAN')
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
    section('Review Prediction Lab', 'Coba Model',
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
        teks = st.text_area('Ulasan', height=140, placeholder='Tulis ulasan Roblox di sini…', key='input_ulasan')
        if st.button('Predict Cluster  →', type='primary', width='stretch'):
            st.session_state['hasil_prediksi'] = prediksi(teks, model, pp) if teks.strip() else None

    with lab_kanan:
        h = st.session_state.get('hasil_prediksi')
        if not h:
            st.markdown(f'<div class="placeholder">{ikon_pixel("blok", 40)}<br><br>Hasil prediksi akan tampil di sini.<br>'
                        'Pilih contoh atau tulis ulasan, lalu klik <b>Predict Cluster</b>.</div>', unsafe_allow_html=True)
        elif h['cluster'] == -1:
            st.markdown(f'<div class="result"><div class="result-no">TIDAK DIKENALI</div>'
                        f'<div class="result-name">Tidak ada kata yang dikenali model</div><br>'
                        f'<div class="mini-lab">Setelah preprocessing</div><div class="mono">{escape(h["bersih"]) or "(kosong)"}</div>'
                        f'<div class="note" style="margin-top:10px">Coba tulis ulasan yang lebih spesifik.</div></div>',
                        unsafe_allow_html=True)
        else:
            peringatan = '' if pp.cukup_panjang(h['bersih']) else (
                f'<div class="warn">Hanya {len(h["bersih"].split())} token setelah preprocessing '
                f'(data latih minimal {pp.min_token}), jadi hasil kurang andal.</div>')
            chips = ''.join(f'<span class="chip">{escape(w)}</span>' for w in KATA[h['cluster']][:8])
            ikon = GAYA_CLUSTER.get(h['nama'], ('blok', ''))[0]
            st.markdown(f"""
            <div class="result">
              <div class="result-head">{ikon_pixel(ikon, 46)}
                <div><div class="result-no">PREDIKSI · CLUSTER C{h['cluster']}</div>
                <div class="result-name">{escape(h['nama'])}</div></div></div>
              <div class="mini-lab" style="margin-top:16px">Setelah preprocessing</div><div class="mono">{escape(h['bersih'])}</div>
              {peringatan}
              <div class="mini-lab" style="margin-top:14px">Kata kunci cluster</div><div class="chips">{chips}</div>
            </div>""", unsafe_allow_html=True)
            jarak_df = pd.DataFrame({'label': [f'C{c} · {NAMA[c]}' for c in range(K)], 'jarak': h['jarak'],
                                     'terpilih': [c == h['cluster'] for c in range(K)]})
            st.markdown('<div class="mini-lab" style="margin-top:20px">Jarak ke setiap cluster</div>', unsafe_allow_html=True)
            grafik_jarak = alt.Chart(jarak_df).mark_bar(cornerRadiusEnd=6, height=18).encode(
                y=alt.Y('label:N', sort=alt.EncodingSortField('jarak', order='ascending'), title=None,
                        axis=alt.Axis(labelLimit=360, labelColor=TEKS, ticks=False, domain=False)),
                x=alt.X('jarak:Q', title='Jarak ke centroid (makin kecil makin dekat)'),
                color=alt.condition('datum.terpilih', alt.value(HIJAU), alt.value('#D9CCBA')),
                tooltip=[alt.Tooltip('label:N', title='Cluster'), alt.Tooltip('jarak:Q', title='Jarak', format='.3f')])
            st.altair_chart(grafik_jarak.properties(height=K * 40 + 10), width='stretch')

    section_tengah('PREDIKSI BANYAK ULASAN (CSV)')
    st.markdown('<div class="note">Unggah file CSV dengan satu kolom teks ulasan. Setiap baris diprediksi dengan model '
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
            st.altair_chart(alt.Chart(hitung).mark_bar(cornerRadiusEnd=6, height=20, color=HIJAU).encode(
                y=alt.Y('nama_cluster:N', sort='-x', title=None, axis=alt.Axis(labelLimit=380, labelColor=TEKS, ticks=False)),
                x=alt.X('jumlah:Q', title='Jumlah ulasan'), tooltip=['nama_cluster', 'jumlah'])
                .properties(height=len(hitung) * 34 + 20), width='stretch')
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
        y=alt.Y(f'{judul_sumbu}:N', title=None, sort=list(df.index), axis=alt.Axis(labelLimit=200, labelColor=TEKS, ticks=False)),
        x=alt.X('Nilai:Q', title=None))
    batang = dasar.mark_bar(cornerRadiusEnd=5, height=14).encode(
        color=alt.condition('datum.dipilih', alt.value(HIJAU), alt.value('#D9CCBA')),
        tooltip=[judul_sumbu, 'Metrik', alt.Tooltip('Nilai:Q', format='.3f')])
    label = dasar.mark_text(align='left', dx=4, color=TEKS_2, fontSize=10, font=MONO).encode(
        text=alt.Text('Nilai:Q', format='.3f'))
    return (batang + label).properties(width=260, height=len(df) * 26 + 10).facet(
        facet=alt.Facet('Metrik:N', sort=metrik, title=None), columns=3).resolve_scale(x='independent')


with tab_evaluation:
    section('Model Evaluation Center', 'Evaluasi Model',
            'Semua nilai berasal dari notebook penelitian (file evaluasi di folder data/), tidak dihitung ulang di aplikasi.')
    st.markdown("""
    <div class="mgrid">
     <div class="mcard"><b>Silhouette</b><span class="dir">↑ TINGGI</span><p>Seberapa jelas ulasan terpisah dari cluster lain (cosine).</p></div>
     <div class="mcard"><b>Davies-Bouldin</b><span class="dir">↓ RENDAH</span><p>Rasio sebaran di dalam cluster terhadap jarak antar cluster.</p></div>
     <div class="mcard"><b>Calinski-Harabasz</b><span class="dir">↑ TINGGI</span><p>Rasio variasi antar cluster terhadap variasi di dalam cluster.</p></div>
     <div class="mcard"><b>Coherence NPMI</b><span class="dir">↑ TINGGI</span><p>Apakah kata kunci cluster memang sering muncul bersama dalam satu ulasan.</p></div>
     <div class="mcard"><b>Stabilitas ARI</b><span class="dir">→ MENDEKATI 1</span><p>Konsistensi hasil K-Means antar 5 seed berbeda.</p></div>
    </div>
    <div class="note">Pada teks ulasan yang pendek, silhouette umumnya kecil. Karena itu keputusan tidak bergantung pada satu metrik saja.</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sub-title">Pemilihan jumlah cluster (k)</div>'
                f'<div class="note">K-Means dicoba untuk k = 2–12. Dipilih k terkecil ≥ 3 dengan cluster terbesar ≤ 40% '
                f'dokumen, yaitu <b style="color:{HIJAU_TUA}">k = {K}</b> (garis putus-putus).</div>', unsafe_allow_html=True)
    ek = evaluasi['k'].reset_index()
    metrik_k = ['Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz', 'Coherence NPMI', 'Stabilitas (ARI)', 'Cluster terbesar (%)']
    panjang = ek.melt(id_vars='k', value_vars=[m for m in metrik_k if m in ek], var_name='Metrik', value_name='Nilai')
    dasar_k = alt.Chart(panjang)
    garis_k = dasar_k.mark_line(color=HIJAU, strokeWidth=3, point=alt.OverlayMarkDef(color=COKELAT, size=45, shape='square')).encode(
        x=alt.X('k:O', title='k', axis=alt.Axis(labelAngle=0)), y=alt.Y('Nilai:Q', title=None, scale=alt.Scale(zero=False)),
        tooltip=['Metrik', 'k', alt.Tooltip('Nilai:Q', format='.3f')])
    aturan = dasar_k.transform_filter(f'datum.k == {K}').mark_rule(color=COKELAT, strokeDash=[5, 4], strokeWidth=1.8).encode(x='k:O')
    grafik_k = alt.layer(garis_k, aturan).properties(width=290, height=170).facet(
        facet=alt.Facet('Metrik:N', sort=metrik_k, title=None), columns=3).resolve_scale(y='independent')
    st.altair_chart(grafik_k, width='content')
    with st.expander('Tabel lengkap pemilihan k'):
        st.dataframe(evaluasi['k'].round(3), width='stretch')

    st.markdown('<div class="sub-title">Perbandingan algoritma</div>'
                f'<div class="note">Ketiga algoritma memakai k = {K}. Silhouette, Davies-Bouldin, dan Calinski-Harabasz dihitung '
                'di ruang LSA yang dioptimasi K-Means, sehingga cenderung menguntungkan K-Means. Coherence NPMI dan ukuran '
                'cluster terbesar lebih adil untuk membandingkan. Batang hijau = algoritma terpilih.</div>', unsafe_allow_html=True)
    st.altair_chart(grafik_perbandingan(evaluasi['algoritma'], 'Algoritma', model['algoritma']), width='content')

    st.markdown('<div class="sub-title">Perbandingan skenario preprocessing & representasi</div>'
                f'<div class="note">K-Means k = {K} pada setiap representasi. Nilai antar skenario hanya indikasi, karena ruang '
                'fitur dan kosakatanya berbeda. Batang hijau = representasi utama (TF-IDF unigram + bigram).</div>',
                unsafe_allow_html=True)
    st.altair_chart(grafik_perbandingan(evaluasi['skenario'], 'Skenario', 'tfidf_unigram_bigram'), width='content')
    with st.expander('Tabel perbandingan algoritma & skenario'):
        st.dataframe(evaluasi['algoritma'].round(3), width='stretch')
        st.dataframe(evaluasi['skenario'].round(3), width='stretch')

    st.markdown('<div class="sub-title">Analisis tambahan: cluster vs Aspect bawaan dataset</div>'
                '<div class="note">Persentase ulasan di tiap cluster yang memiliki Aspect tersebut (satu ulasan bisa punya '
                'lebih dari satu Aspect). Aspect tidak dipakai saat clustering; hanya pembanding setelahnya.</div>',
                unsafe_allow_html=True)
    nama_idx = evaluasi['aspect'].index.name or 'index'
    asp = evaluasi['aspect'].reset_index().melt(id_vars=nama_idx, var_name='Aspect', value_name='Persen')
    asp = asp.rename(columns={nama_idx: 'Cluster'})
    panas = alt.Chart(asp).encode(
        x=alt.X('Aspect:N', title=None, axis=alt.Axis(labelAngle=0, labelColor=TEKS, orient='top', ticks=False, domain=False)),
        y=alt.Y('Cluster:N', title=None, axis=alt.Axis(labelLimit=360, labelColor=TEKS, ticks=False, domain=False)))
    kotak = panas.mark_rect(cornerRadius=6, stroke=LATAR, strokeWidth=4).encode(
        color=alt.Color('Persen:Q', scale=alt.Scale(range=['#F3ECE1', '#CFE5C4', '#8CCB6E', HIJAU_TUA]), legend=None),
        tooltip=['Cluster', 'Aspect', alt.Tooltip('Persen:Q', format='.1f')])
    angka = panas.mark_text(font=MONO, fontSize=12).encode(
        text=alt.Text('Persen:Q', format='.1f'),
        color=alt.condition('datum.Persen > 65', alt.value('#FFFFFF'), alt.value(TEKS)))
    st.altair_chart((kotak + angka).properties(height=len(evaluasi['aspect']) * 44 + 30), width='stretch')


# ===========================================================================
# FOOTER 
# ===========================================================================
swatch = ''.join(f'<span style="background:{w}" title="{w}"></span>' for w in [HIJAU, COKELAT, KREM, LANGIT, PUTIH])
st.markdown(f"""
<div class="footer-wrap">
  {strip_rumput()}
  <div class="footer">
    <div><div class="mini-lab">Final Project</div><b>Text Mining — Kelompok 9</b><br>
      Program Studi Sains Data<br>Departemen Statistika, ITS</div>
    <div><div class="mini-lab">Dataset</div><a href="https://zenodo.org/records/17982361" target="_blank">Roblox App Reviews
      for Aspect-Based Sentiment Analysis</a> (Zenodo)<br>Lisensi data: CC BY 4.0</div>
    <div><div class="mini-lab">Model</div>TF-IDF unigram + bigram<br>LSA {n_komponen} komponen + {escape(model['algoritma'])} (k = {K})
      <div class="swatches">{swatch}</div></div>
  </div>
</div>""", unsafe_allow_html=True)
