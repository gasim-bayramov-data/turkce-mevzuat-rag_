"""Değerlendirme metrikleri. Hepsi saf fonksiyon, model ya da internet gerektirmez."""
import re

from arama import kucult, tokenize


# ---------- retrieval ----------

def hit_recall_rr(beklenen, gelen):
    """beklenen: doğru kaynak id'leri (küme). gelen: sıralı id listesi (en iyi başta).

    hit    : beklenenlerden en az biri geldi mi (0/1)
    recall : beklenenlerin kaçı geldi
    rr     : ilk doğru kaynağın sırasının tersi (1/sıra), hiç gelmediyse 0
    """
    beklenen = set(beklenen)
    bulunan = beklenen & set(gelen)
    rr = 0.0
    for sira, g in enumerate(gelen, start=1):
        if g in beklenen:
            rr = 1.0 / sira
            break
    return float(bool(bulunan)), len(bulunan) / len(beklenen), rr


def ortalama(degerler):
    degerler = list(degerler)
    return sum(degerler) / len(degerler) if degerler else 0.0


# ---------- cevap kalitesi ----------

def atiflari_cikar(cevap):
    """Cevaptaki [Parça 3], [Parça 3, 5] gibi atıflardan parça numaralarını çıkarır."""
    numaralar = set()
    for grup in re.findall(r"Par[çc]a\s*([\d,\s ve]+)", cevap, flags=re.I):
        numaralar |= {int(n) for n in re.findall(r"\d+", grup)}
    return numaralar


def atif_dogrulugu(atiflar, beklenen_idler, idler):
    """Atıf yapılan parçaların id'lerini beklenenlerle karşılaştırır.

    precision: atıf yapılanların kaçı doğru kaynak
    recall   : doğru kaynakların kaçına atıf yapıldı
    Hiç atıf yoksa precision 0 sayılır.
    """
    atif_idler = {idler[i] for i in atiflar if 0 <= i < len(idler)}
    beklenen = set(beklenen_idler)
    if not atif_idler:
        return 0.0, 0.0
    ortak = atif_idler & beklenen
    return len(ortak) / len(atif_idler), len(ortak) / len(beklenen)


def reddetti(cevap):
    """Model 'bulamadım' dedi mi? (kapsam dışı sorularda doğru davranış budur)"""
    c = kucult(cevap)
    return "bulamadım" in c or "bulamadim" in c


def bilgi_kapsama(beklenen_cevap, cevap, kok=5):
    """Beklenen cevaptaki anahtar terimlerin (kök + sayı) kaçı model cevabında geçiyor.

    Kaba bir ölçü: cümle kurulumunu değil içeriği yoklar. 'otuz gün' ile '30 gün' yazılırsa
    kaçırır, bu yüzden tek başına değil hakem puanıyla birlikte oku.
    """
    hedef = set(tokenize(beklenen_cevap, kok))
    if not hedef:
        return 0.0
    return len(hedef & set(tokenize(cevap, kok))) / len(hedef)
