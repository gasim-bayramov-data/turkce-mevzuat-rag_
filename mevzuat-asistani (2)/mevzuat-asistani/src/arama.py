"""Hibrit arama: dense (embedding) + sparse (BM25) + RRF birleştirme + isteğe bağlı reranker.

Bu dosya tek başına çalışır (notebook'a olduğu gibi gömülüyor), başka yerel modüle bağımlı değil.

Akış:
  1. dense : sorgu vektörü ile parça vektörleri arasında kosinüs benzerliği (FAISS ya da numpy)
  2. sparse: BM25, Türkçe için kelime köküne yaklaşık "ilk N harf" yöntemiyle
  3. RRF   : iki sıralamayı skor yerine SIRA üzerinden birleştirir
  4. rerank: ilk `aday` parçayı cross-encoder ile (soru, parça) çifti olarak yeniden puanlar
"""
import math
import re
from collections import Counter

import numpy as np

# ---------------------------------------------------------------- metin işleme

DURAK = {
    "ve", "ile", "bir", "bu", "şu", "o", "için", "veya", "ya", "da", "de", "ki", "mi", "mı", "mu", "mü",
    "olarak", "olan", "olup", "her", "gibi", "kadar", "ise", "ancak", "ayrıca", "daha", "en", "çok",
    "ne", "nasıl", "nedir", "hangi", "kaç", "kim", "var", "yok", "göre", "sonra", "önce", "içinde",
    "the", "of", "and", "to", "in", "or", "for", "a", "is",
}
_KELIME = re.compile(r"[^\W_]+", re.UNICODE)


def kucult(metin):
    """Türkçe küçültme: İ -> i, I -> ı (Python'un varsayılanı bunu yanlış yapar)."""
    return metin.replace("İ", "i").replace("I", "ı").lower()


def tokenize(metin, kok=5):
    """Küçült, kelimelere ayır, durak kelimeleri at, kelimeleri ilk `kok` harfe indir.

    Türkçe ekli bir dil olduğu için 'kişisel', 'kişisel verinin', 'kişiye' gibi biçimlerin
    eşleşmesi gerekir. Gerçek bir kök bulucu (morfolojik analiz) kadar iyi değil ama
    ek bağımlılık istemiyor. kok=0 verirsen kısaltma yapılmaz.
    Sayılar (30, 11, 6698) olduğu gibi kalır, mevzuatta önemliler.
    """
    sonuc = []
    for k in _KELIME.findall(kucult(metin)):
        if k.isdigit():
            sonuc.append(k)
        elif len(k) >= 2 and k not in DURAK:
            sonuc.append(k[:kok] if kok else k)
    return sonuc


# ---------------------------------------------------------------- BM25

class BM25:
    """Okapi BM25. Ters indeksle çalışır, harici paket gerektirmez."""

    def __init__(self, belgeler, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(belgeler)
        self.uzunluk = np.array([len(d) for d in belgeler], dtype=float)
        self.ort = float(self.uzunluk.mean()) if self.n else 0.0
        self.gonderi = {}  # terim -> [(belge_no, frekans)]
        for i, d in enumerate(belgeler):
            for t, f in Counter(d).items():
                self.gonderi.setdefault(t, []).append((i, f))
        self.idf = {t: math.log(1 + (self.n - len(g) + 0.5) / (len(g) + 0.5))
                    for t, g in self.gonderi.items()}

    def skorla(self, sorgu):
        skor = np.zeros(self.n)
        ort = self.ort or 1.0
        for t in set(sorgu):
            for i, f in self.gonderi.get(t, ()):
                norm = f + self.k1 * (1 - self.b + self.b * self.uzunluk[i] / ort)
                skor[i] += self.idf[t] * f * (self.k1 + 1) / norm
        return skor


# ---------------------------------------------------------------- RRF

def rrf(siralamalar, k=60, agirliklar=None):
    """Reciprocal Rank Fusion.

    siralamalar: her biri en iyiden en kötüye parça numaraları listesi olan listeler.
    Bir parçanın skoru = toplam( ağırlık / (k + sıra) ). Skorlar farklı ölçeklerde
    olduğu (kosinüs ~0-1, BM25 ~0-20) için skorları değil sıraları birleştiriyoruz.
    k=60 orijinal makaledeki değerdir.
    """
    skor = {}
    for s, sira in enumerate(siralamalar):
        w = agirliklar[s] if agirliklar else 1.0
        for r, i in enumerate(sira, start=1):
            skor[i] = skor.get(i, 0.0) + w / (k + r)
    return sorted(skor.items(), key=lambda x: -x[1])


# ---------------------------------------------------------------- Retriever

class Retriever:
    """Parçalar üzerinde dense / sparse / hibrit arama ve isteğe bağlı rerank.

    embeddings : (N, d) parça vektörleri, L2-normalize edilmiş olmalı
                 (model.encode(..., normalize_embeddings=True)). Böylece iç çarpım = kosinüs.
    model      : .encode(liste, normalize_embeddings=True) olan nesne (SentenceTransformer)
    reranker   : .predict([(soru, parça), ...]) olan nesne (CrossEncoder) ya da None
    """

    MODLAR = ("dense", "sparse", "hibrit")

    def __init__(self, parcalar, embeddings, model, reranker=None, kok=5):
        self.parcalar = list(parcalar)
        self.model, self.reranker, self.kok = model, reranker, kok
        self.emb = np.ascontiguousarray(embeddings, dtype="float32")
        if len(self.emb) != len(self.parcalar):
            raise ValueError("Parça sayısı ile embedding sayısı farklı.")
        self.bm25 = BM25([tokenize(p, kok) for p in self.parcalar])
        try:
            import faiss
            self._faiss = faiss.IndexFlatIP(self.emb.shape[1])  # iç çarpım
            self._faiss.add(self.emb)
        except ImportError:
            self._faiss = None  # faiss yoksa numpy ile aynı sonucu verir

    # -- tek tek aramalar: [(parça_no, skor), ...] en iyiden kötüye

    def _vektor(self, soru):
        v = self.model.encode([soru], normalize_embeddings=True)[0]
        return np.asarray(v, dtype="float32")

    def dense(self, soru, n=20):
        v, n = self._vektor(soru), min(n, len(self.parcalar))
        if self._faiss is not None:
            skor, sira = self._faiss.search(v[None, :], n)
            return [(int(i), float(s)) for i, s in zip(sira[0], skor[0]) if i != -1]
        skor = self.emb @ v
        sira = np.argsort(-skor)[:n]
        return [(int(i), float(skor[i])) for i in sira]

    def sparse(self, soru, n=20):
        skor = self.bm25.skorla(tokenize(soru, self.kok))
        sira = np.argsort(-skor)[:n]
        return [(int(i), float(skor[i])) for i in sira if skor[i] > 0]  # eşleşmeyenleri alma

    # -- ana arama

    def ara(self, soru, k=5, mod="hibrit", aday=20, rerank=None, rrf_k=60, agirliklar=None):
        """En iyi k parçayı sözlük listesi olarak döndürür.

        Her sonuç: i (parça no), skor (son sıralamadaki skor), dense_sira, sparse_sira (1'den
        başlar, yoksa None) ve rerank yapıldıysa rerank_skoru.
        mod    : "dense", "sparse" ya da "hibrit" (dense + sparse + RRF)
        aday   : reranker'a girecek / RRF'ye girecek aday sayısı
        rerank : None -> reranker varsa kullan, True/False -> zorla
        """
        if mod not in self.MODLAR:
            raise ValueError(f"mod {self.MODLAR} içinden biri olmalı")
        n = max(aday, k)

        d = self.dense(soru, n) if mod in ("dense", "hibrit") else []
        s = self.sparse(soru, n) if mod in ("sparse", "hibrit") else []
        d_sira = {i: r for r, (i, _) in enumerate(d, 1)}
        s_sira = {i: r for r, (i, _) in enumerate(s, 1)}

        if mod == "dense":
            adaylar = d
        elif mod == "sparse":
            adaylar = s
        else:
            adaylar = rrf([[i for i, _ in d], [i for i, _ in s]], k=rrf_k, agirliklar=agirliklar)
        adaylar = adaylar[:aday]

        sonuc = [{"i": i, "skor": sk, "dense_sira": d_sira.get(i), "sparse_sira": s_sira.get(i)}
                 for i, sk in adaylar]

        kullan = (self.reranker is not None) if rerank is None else (rerank and self.reranker is not None)
        if kullan and sonuc:
            puan = self.reranker.predict([(soru, self.parcalar[r["i"]]) for r in sonuc])
            for r, p in zip(sonuc, puan):
                r["rerank_skoru"] = float(p)
                r["skor"] = float(p)
            sonuc.sort(key=lambda r: -r["rerank_skoru"])
        return sonuc[:k]
