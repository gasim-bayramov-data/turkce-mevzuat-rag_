"""Bir PDF'i ya da .jsonl veri setini parçalayıp vektör indeksine çevirir.

Örnekler:
    python src/indeksle.py data/kvkk_maddeler.jsonl
    python src/indeksle.py sozlesme.pdf --uzunluk 600

Çıktı data/index/ içine yazılır: embeddings.npy (normalize vektörler) ve parcalar.json.
BM25 indeksi dosyaya yazılmaz, yüklerken saniyeler içinde kurulur.
"""
import argparse
from pathlib import Path

import ortak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dosya", help=".pdf veya .jsonl dosyası")
    ap.add_argument("--uzunluk", type=int, default=500, help="PDF için parça uzunluğu (karakter)")
    a = ap.parse_args()

    yol = Path(a.dosya)
    if not yol.exists():
        raise SystemExit(f"Dosya bulunamadı: {yol}")

    if yol.suffix.lower() == ".pdf":
        parcalar, idler = ortak.parcala(ortak.pdf_metni(yol), a.uzunluk), None
    elif yol.suffix.lower() == ".jsonl":
        parcalar, idler = ortak.jsonl_parcalari(yol)
    else:
        raise SystemExit("Sadece .pdf ve .jsonl destekleniyor.")

    if not parcalar:
        raise SystemExit("Metin çıkmadı. Taranmış (resim) bir PDF olabilir.")

    ortak.indeks_olustur(parcalar, idler)
    print(f"{len(parcalar)} parça indekslendi -> {ortak.INDEKS_KLASORU}")


if __name__ == "__main__":
    main()
