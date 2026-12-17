"""Sistemin başarısını data/soru_cevap.jsonl ile ölçer.

1) RETRIEVAL (varsayılan, LLM ve API anahtarı gerekmez)
   Dört arama modunu aynı sorularla karşılaştırır: dense, sparse (BM25), hibrit (RRF),
   hibrit + rerank. Her biri için:
     hit@k    beklenen kaynaklardan en az biri ilk k içinde mi
     recall@k beklenen kaynakların kaçı ilk k içinde (çok maddeli sorular için asıl ölçü bu)
     MRR      ilk doğru kaynağın sırasının tersinin ortalaması
   Kapsam dışı sorular (kaynak_id boş) bu bölümde hesaba katılmaz.

2) CEVAP KALİTESİ (--cevap, DeepSeek anahtarı gerekir)
   Hibrit (+rerank) ile cevap üretir ve ölçer:
     atıf precision/recall  cevaptaki [Parça N] atıfları doğru maddeleri gösteriyor mu
     bilgi kapsaması        beklenen cevabın anahtar terimleri cevapta geçiyor mu (kaba ölçü)
     red oranı              kapsam dışı sorulara "bulamadım" diyor mu
     hakem puanı (--hakem)  LLM, cevabı referans cevapla karşılaştırıp 0/1/2 verir

Önce:  python src/indeksle.py data/kvkk_maddeler.jsonl
Sonra: python src/degerlendir.py
       python src/degerlendir.py --cevap --hakem --kaydet
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import metrikler
import ortak

MODLAR = [
    ("dense", "dense", False),
    ("sparse (BM25)", "sparse", False),
    ("hibrit (RRF)", "hibrit", False),
    ("hibrit + rerank", "hibrit", True),
]

HAKEM_MESAJI = (
    "Sen titiz bir değerlendiricisin. Sana bir soru, referans cevap ve bir model cevabı verilecek. "
    "Model cevabını yalnızca referans cevaba göre değerlendir, kendi bilginle değil. "
    "Puan: 2 = referanstaki tüm önemli bilgiler doğru verilmiş; "
    "1 = kısmen doğru veya önemli bir bilgi eksik; 0 = yanlış, alakasız ya da cevap yok. "
    "Sadece şu JSON'u döndür, başka bir şey yazma: {\"puan\": 0, \"gerekce\": \"tek cümle\"}"
)


def sorulari_yukle(yol):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


# ------------------------------------------------------------------ retrieval

def retrieval_degerlendir(retriever, idler, sorular, k, aday):
    cevaplanabilir = [q for q in sorular if q["kaynak_id"]]
    sonuc = {}
    for ad, mod, rr in MODLAR:
        if rr and retriever.reranker is None:
            continue
        t0, satirlar = time.time(), []
        for q in cevaplanabilir:
            bulunan = retriever.ara(q["soru"], k=k, mod=mod, aday=aday, rerank=rr)
            gelen = [idler[b["i"]] for b in bulunan]
            hit, recall, rrank = metrikler.hit_recall_rr(q["kaynak_id"], gelen)
            satirlar.append({"id": q["id"], "tur": q.get("tur", ""), "hit": hit, "recall": recall,
                             "rr": rrank, "beklenen": q["kaynak_id"], "gelen": gelen})
        sonuc[ad] = {
            "hit": metrikler.ortalama(s["hit"] for s in satirlar),
            "recall": metrikler.ortalama(s["recall"] for s in satirlar),
            "mrr": metrikler.ortalama(s["rr"] for s in satirlar),
            "sure_sn": round(time.time() - t0, 2),
            "satirlar": satirlar,
        }
    return sonuc, len(cevaplanabilir)


def retrieval_yazdir(sonuc, k, soru_sayisi):
    print(f"\n=== Retrieval ({soru_sayisi} soru, k={k}) ===\n")
    print(f"{'mod':<18}{'hit@%d' % k:>8}{'recall@%d' % k:>11}{'MRR':>8}{'süre(sn)':>11}")
    print("-" * 56)
    for ad, s in sonuc.items():
        print(f"{ad:<18}{s['hit']:>8.2f}{s['recall']:>11.2f}{s['mrr']:>8.2f}{s['sure_sn']:>11.2f}")

    son = list(sonuc)[-1]
    kaciranlar = [s for s in sonuc[son]["satirlar"] if s["recall"] < 1]
    print(f"\n'{son}' modunda eksik kalan sorular:" + ("" if kaciranlar else " yok"))
    for s in kaciranlar:
        print(f"  {s['id']:>4} [{s['tur']}]  beklenen={s['beklenen']}  gelen={s['gelen']}")


# ------------------------------------------------------------------ cevap kalitesi

def hakem_puani(istemci, soru, beklenen, cevap):
    """(puan, gerekçe) döndürür. Puan 0, 0.5 ya da 1; hakem cevabı ayrıştırılamazsa None."""
    try:
        r = istemci.chat.completions.create(
            model=ortak.LLM_MODEL,
            messages=[{"role": "system", "content": HAKEM_MESAJI},
                      {"role": "user", "content":
                       f"Soru: {soru}\n\nReferans cevap: {beklenen}\n\nModel cevabı: {cevap}"}],
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        j = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))
        return int(j["puan"]) / 2, j.get("gerekce", "")
    except Exception as e:  # hakem hatası değerlendirmeyi durdurmasın
        return None, f"hakem hatası: {e}"


def cevap_degerlendir(retriever, idler, sorular, k, aday, rerank, istemci, hakem):
    satirlar = []
    for q in sorular:
        bulunan = retriever.ara(q["soru"], k=k, mod="hibrit", aday=aday, rerank=rerank)
        cevap = ortak.cevapla(q["soru"], retriever.parcalar, bulunan, istemci)
        s = {"id": q["id"], "tur": q.get("tur", ""), "cevap": cevap}
        if q["kaynak_id"]:
            p, r = metrikler.atif_dogrulugu(metrikler.atiflari_cikar(cevap), q["kaynak_id"], idler)
            s.update(atif_precision=p, atif_recall=r,
                     kapsama=metrikler.bilgi_kapsama(q["beklenen_cevap"], cevap))
            if hakem:
                s["hakem"], s["hakem_gerekce"] = hakem_puani(istemci, q["soru"], q["beklenen_cevap"], cevap)
        else:
            s["reddetti"] = metrikler.reddetti(cevap)
        satirlar.append(s)
        print(f"  {q['id']:>4} tamam")
    return satirlar


def cevap_yazdir(satirlar):
    normal = [s for s in satirlar if "kapsama" in s]
    disi = [s for s in satirlar if "reddetti" in s]
    print(f"\n=== Cevap kalitesi ({len(normal)} normal, {len(disi)} kapsam dışı soru) ===\n")
    print(f"{'id':>4}  {'atıf P':>7} {'atıf R':>7} {'kapsama':>8} {'hakem':>6}")
    for s in normal:
        h = "-" if s.get("hakem") is None else f"{s['hakem']:.1f}"
        print(f"{s['id']:>4}  {s['atif_precision']:>7.2f} {s['atif_recall']:>7.2f} {s['kapsama']:>8.2f} {h:>6}")
    for s in disi:
        print(f"{s['id']:>4}  kapsam dışı -> {'doğru: bulamadım dedi' if s['reddetti'] else 'YANLIŞ: cevap uydurdu'}")

    print("\nOrtalamalar")
    print(f"  atıf precision : {metrikler.ortalama(s['atif_precision'] for s in normal):.2f}")
    print(f"  atıf recall    : {metrikler.ortalama(s['atif_recall'] for s in normal):.2f}")
    print(f"  bilgi kapsaması: {metrikler.ortalama(s['kapsama'] for s in normal):.2f}")
    hakemli = [s["hakem"] for s in normal if s.get("hakem") is not None]
    if hakemli:
        print(f"  hakem puanı    : {metrikler.ortalama(hakemli):.2f}  ({len(hakemli)} soru)")
    if disi:
        print(f"  doğru red oranı: {metrikler.ortalama(s['reddetti'] for s in disi):.2f}  ({len(disi)} soru)")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sorular", default="data/soru_cevap.jsonl")
    ap.add_argument("-k", type=int, default=3, help="retrieval metrikleri için k")
    ap.add_argument("--baglam-k", type=int, default=5, help="cevap üretirken modele verilen parça sayısı")
    ap.add_argument("--aday", type=int, default=20, help="RRF/reranker aday sayısı")
    ap.add_argument("--rerank-yok", action="store_true", help="reranker'ı yükleme ve tabloya katma")
    ap.add_argument("--cevap", action="store_true", help="cevap kalitesini de ölç (DeepSeek anahtarı gerekir)")
    ap.add_argument("--hakem", action="store_true", help="--cevap ile birlikte LLM hakem puanı ekle")
    ap.add_argument("--kaydet", nargs="?", const="sonuclar/degerlendirme.json", metavar="DOSYA",
                    help="sonuçları JSON olarak yaz")
    a = ap.parse_args()

    retriever, idler = ortak.retriever_yukle(rerank=not a.rerank_yok)
    if idler and isinstance(idler[0], int):
        raise SystemExit("Bu indeks PDF'ten üretilmiş (id'ler sayı). Değerlendirme için "
                         "data/kvkk_maddeler.jsonl ile indeksle.")

    sorular = sorulari_yukle(a.sorular)
    bilinmeyen = {i for q in sorular for i in q["kaynak_id"]} - set(idler)
    if bilinmeyen:
        print(f"UYARI: soru setindeki bu kaynak id'leri indekste yok: {sorted(bilinmeyen)}")

    rapor = {"tarih": datetime.now().isoformat(timespec="seconds"), "k": a.k, "aday": a.aday,
             "embedding_modeli": ortak.EMBEDDING_MODEL,
             "reranker_modeli": None if a.rerank_yok else ortak.RERANKER_MODEL,
             "parca_sayisi": len(idler), "soru_sayisi": len(sorular)}

    sonuc, n = retrieval_degerlendir(retriever, idler, sorular, a.k, a.aday)
    retrieval_yazdir(sonuc, a.k, n)
    rapor["retrieval"] = sonuc

    if a.cevap:
        print("\nCevaplar üretiliyor...")
        satirlar = cevap_degerlendir(retriever, idler, sorular, a.baglam_k, a.aday,
                                     not a.rerank_yok, ortak.llm_istemcisi(), a.hakem)
        cevap_yazdir(satirlar)
        rapor["cevap"] = {"llm_modeli": ortak.LLM_MODEL, "satirlar": satirlar}

    if a.kaydet:
        yol = Path(a.kaydet)
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nSonuçlar yazıldı: {yol}")

    if len(idler) < 50:
        print(f"\nNot: indekste sadece {len(idler)} parça var. Bu kadar küçük bir havuzda modlar arası "
              "fark küçük çıkar; asıl fark tam mevzuat metniyle (yüzlerce madde) görünür.")


if __name__ == "__main__":
    main()
