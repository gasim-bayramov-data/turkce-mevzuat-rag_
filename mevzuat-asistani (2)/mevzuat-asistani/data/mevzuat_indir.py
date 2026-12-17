"""
mevzuat.gov.tr'den kanun metinlerini indirip madde madde JSONL'e çevirir.

Kurulum:  pip install requests pymupdf
Kullanım: python mevzuat_indir.py

NOT: Kanun/yönetmelik metinleri FSEK m.31 gereği telif koruması dışındadır.
URL kalıbı değişmiş olabilir; çalışmazsa mevzuat.gov.tr'den PDF'i elle indirip
dosya adını pdf_klasoru içine koy (örn. 6698.pdf).
"""
import json, re, time, pathlib
import requests
import fitz  # pymupdf

# (kanun_no, ad)
KANUNLAR = [
    (6698, "Kişisel Verilerin Korunması Kanunu"),
    (5237, "Türk Ceza Kanunu"),
    (6098, "Türk Borçlar Kanunu"),
    (4857, "İş Kanunu"),
    (6502, "Tüketicinin Korunması Hakkında Kanun"),
    (6563, "Elektronik Ticaretin Düzenlenmesi Hakkında Kanun"),
    (5651, "İnternet Ortamında Yapılan Yayınların Düzenlenmesi Hakkında Kanun"),
    (4982, "Bilgi Edinme Hakkı Kanunu"),
]
URL = "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.{no}.pdf"
PDF_DIR = pathlib.Path("pdf_klasoru"); PDF_DIR.mkdir(exist_ok=True)
CIKTI = "mevzuat_maddeler.jsonl"

# "MADDE 12 –" veya "Madde 12-" ile başlayan satırlar
MADDE_RE = re.compile(r"^\s*(?:MADDE|Madde)\s+(\d+)\s*[–\-—]", re.M)


def indir(no):
    yol = PDF_DIR / f"{no}.pdf"
    if not yol.exists():
        r = requests.get(URL.format(no=no), timeout=60,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        yol.write_bytes(r.content)
        time.sleep(1)
    return yol


def metni_oku(yol):
    with fitz.open(yol) as d:
        return "\n".join(p.get_text() for p in d)


def maddelere_bol(metin):
    eslesmeler = list(MADDE_RE.finditer(metin))
    for i, m in enumerate(eslesmeler):
        son = eslesmeler[i + 1].start() if i + 1 < len(eslesmeler) else len(metin)
        govde = re.sub(r"\s+", " ", metin[m.start():son]).strip()
        yield int(m.group(1)), govde


def main():
    with open(CIKTI, "w", encoding="utf-8") as f:
        for no, ad in KANUNLAR:
            try:
                metin = metni_oku(indir(no))
            except Exception as e:
                print(f"[HATA] {no}: {e}")
                continue
            n = 0
            for madde_no, govde in maddelere_bol(metin):
                f.write(json.dumps({
                    "id": f"{no}-m{madde_no}",
                    "kanun_no": no,
                    "kanun": ad,
                    "madde": madde_no,
                    "metin": govde,
                    "kaynak_url": f"https://www.mevzuat.gov.tr/mevzuat?MevzuatNo={no}&MevzuatTur=1&MevzuatTertip=5",
                }, ensure_ascii=False) + "\n")
                n += 1
            print(f"{no} {ad}: {n} madde")


if __name__ == "__main__":
    main()
