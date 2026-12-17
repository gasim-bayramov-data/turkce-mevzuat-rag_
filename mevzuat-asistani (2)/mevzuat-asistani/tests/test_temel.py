"""Çalıştır: python -m unittest discover -s tests -v   (kökten)

Gerçek modeller yerine sahte encoder/reranker kullanır, internet ya da GPU gerekmez.
"""
import hashlib
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import arama  # noqa: E402
import metrikler  # noqa: E402

PARCALAR = [
    "Veri sorumlusu başvuruyu en geç otuz gün içinde ücretsiz sonuçlandırır.",
    "Açık rıza belirli bir konuya ilişkin bilgilendirmeye dayanan özgür iradeyle açıklanan rızadır.",
    "Özel nitelikli kişisel veriler ırk etnik köken din sağlık biyometrik ve genetik verileri kapsar.",
    "Kurula şikâyet cevabı öğrendiği tarihten itibaren otuz gün içinde yapılır.",
    "Veri sorumluları sicili VERBİS kayıt yükümlülüğü Kurul tarafından tutulur.",
]


class SahteEncoder:
    """Kelime kökü başına hash'lenmiş torba vektör: gerçek modelin yerine mekanik testler için."""

    def __init__(self, boyut=128):
        self.boyut = boyut

    def encode(self, metinler, normalize_embeddings=False, show_progress_bar=False):
        m = np.zeros((len(metinler), self.boyut), dtype="float32")
        for r, t in enumerate(metinler):
            for tok in arama.tokenize(t, kok=4):
                m[r, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.boyut] += 1
        if normalize_embeddings:
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        return m


class SahteReranker:
    """Soru ile parçanın ortak (tam) kelime sayısı. predict() arayüzü CrossEncoder ile aynı."""

    def predict(self, ciftler):
        return [len(set(arama.kucult(q).split()) & set(arama.kucult(p).split())) for q, p in ciftler]


def retriever(reranker=None):
    enc = SahteEncoder()
    emb = enc.encode(PARCALAR, normalize_embeddings=True)
    return arama.Retriever(PARCALAR, emb, enc, reranker)


class TokenizeTest(unittest.TestCase):
    def test_turkce_buyuk_harf(self):
        self.assertEqual(arama.kucult("İLGİLİ KİŞİ ISPARTA"), "ilgili kişi ısparta")

    def test_kok_ve_durak(self):
        self.assertEqual(arama.tokenize("Kişisel verinin işlenmesi için", kok=5), ["kişis", "verin", "işlen"])

    def test_sayilar_korunur(self):
        self.assertIn("30", arama.tokenize("30 gün içinde 6698 sayılı"))


class BM25Test(unittest.TestCase):
    def test_nadir_kelime_one_cikar(self):
        bm = arama.BM25([arama.tokenize(p) for p in PARCALAR])
        skor = bm.skorla(arama.tokenize("VERBİS kaydı"))
        self.assertEqual(int(np.argmax(skor)), 4)

    def test_eslesme_yoksa_sifir(self):
        bm = arama.BM25([arama.tokenize(p) for p in PARCALAR])
        self.assertEqual(bm.skorla(["zzzz"]).sum(), 0)


class RRFTest(unittest.TestCase):
    def test_iki_listede_de_ust_sirada_olan_kazanir(self):
        sonuc = arama.rrf([[1, 2, 3], [2, 1, 4]])
        self.assertEqual({sonuc[0][0], sonuc[1][0]}, {1, 2})
        self.assertGreater(sonuc[1][1], dict(sonuc)[3])

    def test_tek_listede_olan_geride_kalir(self):
        sonuc = dict(arama.rrf([[1, 2], [1, 3]]))
        self.assertGreater(sonuc[1], sonuc[2])

    def test_agirlik(self):
        sonuc = arama.rrf([[1], [2]], agirliklar=[1.0, 3.0])
        self.assertEqual(sonuc[0][0], 2)


class RetrieverTest(unittest.TestCase):
    def test_uc_mod_calisir(self):
        r = retriever()
        for mod in ("dense", "sparse", "hibrit"):
            self.assertEqual(r.ara("Kurula şikâyet süresi", k=3, mod=mod)[0]["i"], 3, mod)

    def test_hibrit_sira_bilgisi(self):
        s = retriever().ara("VERBİS sicil", k=2, mod="hibrit")[0]
        self.assertEqual(s["i"], 4)
        self.assertIsNotNone(s["dense_sira"])
        self.assertIsNotNone(s["sparse_sira"])

    def test_rerank_siralamayi_degistirebilir(self):
        r = retriever(SahteReranker())
        sonuc = r.ara("otuz gün içinde başvuru", k=3, mod="hibrit", rerank=True)
        self.assertIn("rerank_skoru", sonuc[0])
        puanlar = [x["rerank_skoru"] for x in sonuc]
        self.assertEqual(puanlar, sorted(puanlar, reverse=True))

    def test_rerank_kapatilabilir(self):
        sonuc = retriever(SahteReranker()).ara("otuz gün", k=2, rerank=False)
        self.assertNotIn("rerank_skoru", sonuc[0])

    def test_gecersiz_mod(self):
        with self.assertRaises(ValueError):
            retriever().ara("x", mod="yok")

    def test_k_parca_sayisini_asarsa(self):
        self.assertLessEqual(len(retriever().ara("otuz gün", k=50, mod="dense")), len(PARCALAR))


class MetrikTest(unittest.TestCase):
    def test_hit_recall_rr(self):
        self.assertEqual(metrikler.hit_recall_rr({"a", "b"}, ["x", "b", "a"]), (1.0, 1.0, 0.5))
        self.assertEqual(metrikler.hit_recall_rr({"a", "b"}, ["x", "y"]), (0.0, 0.0, 0.0))
        self.assertEqual(metrikler.hit_recall_rr({"a", "b"}, ["a", "x"]), (1.0, 0.5, 1.0))

    def test_atiflar(self):
        self.assertEqual(metrikler.atiflari_cikar("... otuz gün [Parça 2] ve [Parça 0, 4]."), {0, 2, 4})
        self.assertEqual(metrikler.atiflari_cikar("atıf yok"), set())

    def test_atif_dogrulugu(self):
        idler = ["m3", "m5", "m13"]
        self.assertEqual(metrikler.atif_dogrulugu({2}, ["m13", "m14"], idler), (1.0, 0.5))
        self.assertEqual(metrikler.atif_dogrulugu(set(), ["m13"], idler), (0.0, 0.0))

    def test_reddetti(self):
        self.assertTrue(metrikler.reddetti("Verilen kaynaklarda bu bilgiyi bulamadım."))
        self.assertFalse(metrikler.reddetti("Süre otuz gündür."))

    def test_bilgi_kapsama(self):
        beklenen = "En geç otuz gün içinde ücretsiz sonuçlandırır."
        self.assertGreater(metrikler.bilgi_kapsama(beklenen, "Başvuru otuz gün içinde ücretsiz sonuçlanır."), 0.7)
        self.assertEqual(metrikler.bilgi_kapsama(beklenen, "alakasız cümle"), 0.0)


if __name__ == "__main__":
    unittest.main()
