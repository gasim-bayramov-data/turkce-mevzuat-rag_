"""İndeksleme -> yükleme -> değerlendirme akışı, gerçek veri setiyle ama sahte modellerle."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "tests"))

import degerlendir  # noqa: E402
import ortak  # noqa: E402
from test_temel import SahteEncoder, SahteReranker  # noqa: E402


class SahteLLM:
    """Bağlamdaki ilk parçaya atıf yapan, kapsam dışı soruda 'bulamadım' diyen sahte istemci."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, **kw):
        sistem, kullanici = messages[0]["content"], messages[1]["content"]
        if "değerlendiricisin" in sistem:
            icerik = '{"puan": 2, "gerekce": "tamam"}'
        elif "Kıdem" in kullanici:
            icerik = "Verilen kaynaklarda bu bilgiyi bulamadım."
        else:
            ilk = kullanici.split("[Parça ")[1].split("]")[0]
            icerik = f"Otuz gün içinde. [Parça {ilk}]"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=icerik))])


class UctanUcaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ortak.embedding_modeli = lambda: SahteEncoder()
        ortak.reranker_modeli = lambda: SahteReranker()
        cls.klasor = Path(tempfile.mkdtemp())
        parcalar, idler = ortak.jsonl_parcalari(KOK / "data" / "kvkk_maddeler.jsonl")
        ortak.indeks_olustur(parcalar, idler, cls.klasor)
        cls.retriever, cls.idler = ortak.retriever_yukle(cls.klasor, rerank=True)
        cls.sorular = degerlendir.sorulari_yukle(KOK / "data" / "soru_cevap.jsonl")

    def test_indeks_yuklenir(self):
        self.assertEqual(len(self.idler), 12)
        self.assertEqual(self.idler[0], "6698-m3")
        self.assertIsNotNone(self.retriever.reranker)

    def test_retrieval_dort_mod(self):
        sonuc, n = degerlendir.retrieval_degerlendir(self.retriever, self.idler, self.sorular, k=3, aday=10)
        self.assertEqual(n, 15)  # 16 sorudan 1'i kapsam dışı
        self.assertEqual(list(sonuc), ["dense", "sparse (BM25)", "hibrit (RRF)", "hibrit + rerank"])
        for s in sonuc.values():
            for m in ("hit", "recall", "mrr"):
                self.assertTrue(0.0 <= s[m] <= 1.0)
        # 12 parçalık havuzda ilk 3'e ilk doğru kaynağı koymak kolay: hibrit makul olmalı
        self.assertGreater(sonuc["hibrit (RRF)"]["hit"], 0.5)

    def test_rerank_yoksa_uc_mod(self):
        r = self.retriever
        eski, r.reranker = r.reranker, None
        try:
            sonuc, _ = degerlendir.retrieval_degerlendir(r, self.idler, self.sorular, k=3, aday=10)
        finally:
            r.reranker = eski
        self.assertEqual(len(sonuc), 3)

    def test_cevap_degerlendirme(self):
        satirlar = degerlendir.cevap_degerlendir(
            self.retriever, self.idler, self.sorular, k=5, aday=10, rerank=True,
            istemci=SahteLLM(), hakem=True)
        self.assertEqual(len(satirlar), 16)
        disi = [s for s in satirlar if "reddetti" in s]
        self.assertEqual(len(disi), 1)
        self.assertTrue(disi[0]["reddetti"])
        normal = [s for s in satirlar if "kapsama" in s]
        self.assertTrue(all(s["hakem"] == 1.0 for s in normal))
        self.assertTrue(all(0 <= s["atif_precision"] <= 1 for s in normal))
        degerlendir.cevap_yazdir(satirlar)  # yazdırma hata vermesin

    def test_soru_seti_tutarli(self):
        bilinmeyen = {i for q in self.sorular for i in q["kaynak_id"]} - set(self.idler)
        self.assertEqual(bilinmeyen, set(), "soru setindeki kaynak id'leri veri setinde yok")


if __name__ == "__main__":
    unittest.main()
