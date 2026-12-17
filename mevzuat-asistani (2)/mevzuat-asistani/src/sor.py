"""Terminalden soru sor. Önce src/indeksle.py ile indeks oluşturmuş olman lazım.

    python src/sor.py                       # hibrit + rerank
    python src/sor.py --mod dense           # sadece embedding
    python src/sor.py --rerank-yok          # reranker'ı yükleme (hızlı başlar)
    python src/sor.py --sadece-ara          # LLM'i çağırma, bulunan parçaları göster
"""
import argparse

import ortak
from arama import Retriever


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", type=int, default=5, help="modele verilecek parça sayısı")
    ap.add_argument("--mod", choices=Retriever.MODLAR, default="hibrit")
    ap.add_argument("--aday", type=int, default=20, help="reranker'a girecek aday sayısı")
    ap.add_argument("--rerank-yok", action="store_true")
    ap.add_argument("--sadece-ara", action="store_true")
    a = ap.parse_args()

    retriever, idler = ortak.retriever_yukle(rerank=not a.rerank_yok)
    istemci = None if a.sadece_ara else ortak.llm_istemcisi()
    print(f"{len(idler)} parça yüklendi (mod={a.mod}, rerank={'kapalı' if a.rerank_yok else 'açık'}). "
          "Çıkmak için boş satır bırak.\n")

    while True:
        soru = input("Soru: ").strip()
        if not soru:
            break
        bulunan = retriever.ara(soru, k=a.k, mod=a.mod, aday=a.aday)
        print()
        for b in bulunan:
            d, s = b["dense_sira"] or "-", b["sparse_sira"] or "-"
            print(f"  [{b['i']}] {idler[b['i']]}  skor={b['skor']:.3f}  (dense #{d}, bm25 #{s})")
            if a.sadece_ara:
                print(f"      {retriever.parcalar[b['i']][:160]}...")
        if not a.sadece_ara:
            print("\n" + ortak.cevapla(soru, retriever.parcalar, bulunan, istemci))
        print()


if __name__ == "__main__":
    main()
