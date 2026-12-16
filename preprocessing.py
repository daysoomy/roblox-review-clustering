"""Preprocessing ulasan Roblox, identik dengan notebook FP Text Mining.

Dipakai oleh Streamlit (dan bisa diimpor di mana saja):

    from preprocessing import Preprocessor
    pp = Preprocessor('preprocessing_config.json', 'stem_cache.json')
    pp.preprocess('tolong kembalikan robux saya')   # -> 'kembali robux'

File config & cache dihasilkan oleh notebook (Bagian 4).
"""
import json
import re


class Preprocessor:
    def __init__(self, config_path='preprocessing_config.json', stem_cache_path='stem_cache.json'):
        with open(config_path, encoding='utf-8') as f:
            cfg = json.load(f)
        self.phrase_map = cfg['phrase_map']
        self.slang_dict = cfg['slang_dict']
        self.domain_terms = set(cfg['domain_terms'])
        self.protected_words = set(cfg['protected_words'])
        self.stem_exceptions = cfg['stem_exceptions']
        self.min_token = cfg['min_token']
        self.stopwords = (set(cfg['standard_stopwords']) | set(cfg['english_stopwords'])
                          | set(cfg['domain_stopwords']))
        try:
            with open(stem_cache_path, encoding='utf-8') as f:
                self.stem_cache = json.load(f)
        except FileNotFoundError:
            self.stem_cache = {}
        self._stemmer = None   # Sastrawi baru dimuat jika ada kata yang belum ada di cache

    # ---- tahap-tahap, urutannya sama dengan notebook ----
    @staticmethod
    def cleaning_text(teks):
        teks = re.sub(r'https?://\S+|www\.\S+', ' ', teks)
        teks = re.sub(r'<.*?>', ' ', teks)
        teks = re.sub(r'[^a-z0-9\s]', ' ', teks)
        return re.sub(r'\s+', ' ', teks).strip()

    def gabung_frasa(self, teks):
        for pola, ganti in self.phrase_map.items():
            teks = re.sub(pola, ganti, teks)
        return teks

    def padatkan(self, tok):
        dua = re.sub(r'(.)\1{2,}', r'\1\1', tok)
        if dua in self.slang_dict or dua in {'maaf', 'saat'}:
            return dua
        return re.sub(r'(.)\1{2,}', r'\1', tok)

    def lepas_afiks_domain(self, w):
        if w.endswith('nya') and w[:-3] in self.domain_terms:
            return w[:-3]
        if w.startswith('nge') and w[3:] in self.domain_terms:
            return w[3:]
        return w

    def normalize_slang(self, tokens):
        hasil = []
        for tok in tokens:
            tok = self.slang_dict.get(self.padatkan(tok), self.padatkan(tok))
            for w in tok.split():
                hasil.append(self.lepas_afiks_domain(w))
        return hasil

    def remove_stopwords(self, tokens):
        return [w for w in tokens if w and w not in self.stopwords and len(w) > 1 and not w.isdigit()]

    def stem_kata(self, w):
        if w in self.protected_words:
            return w
        if w in self.stem_exceptions:
            return self.stem_exceptions[w]
        if w not in self.stem_cache:
            if self._stemmer is None:
                from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
                self._stemmer = StemmerFactory().create_stemmer()
            self.stem_cache[w] = self._stemmer.stem(w)
        return self.stem_cache[w]

    def preprocess(self, teks):
        t = self.gabung_frasa(self.cleaning_text(str(teks).lower()))
        tokens = self.remove_stopwords(self.normalize_slang(t.split()))
        stemmed = [self.stem_kata(w) for w in tokens]
        return ' '.join(w for w in stemmed if len(w) > 1 and w not in self.stopwords)

    def cukup_panjang(self, teks_bersih):
        """True jika jumlah token >= min_token (syarat yang sama dengan data latih)."""
        return len(teks_bersih.split()) >= self.min_token
