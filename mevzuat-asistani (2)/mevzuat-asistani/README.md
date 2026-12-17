# Mevzuat Asistanı

Kanun metinlerine Türkçe soru sorup cevabın hangi parçadan geldiğini görebildiğim küçük bir RAG denemesi. İlk başta sözleşme PDF'leri için yazmıştım, sonra Türk mevzuatına, özellikle de KVKK'ya çevirdim.

Bu bir hukuk danışmanı değil. Cevaplar yanlış olabilir, mutlaka mevzuat.gov.tr'deki güncel metinle karşılaştır.

## Durum

Çalışan bir prototip. Kod, testler ve değerlendirme altyapısı hazır, ama sistemin kalitesini temiz bir veriyle henüz ölçmedim. Ayrıntı aşağıda, "Değerlendirme durumu" başlığında. Bu yüzden README'de bir başarı oranı iddiası yok.

## Nasıl çalışıyor

1. Metin (PDF ya da `data/` içindeki hazır madde listesi) küçük parçalara bölünüyor.
2. Soru gelince parçalar iki ayrı yoldan aranıyor:
   - **dense:** sentence-transformers ile vektöre çevirip kosinüs benzerliğine bakıyorum (FAISS).
   - **sparse:** BM25. Türkçe ekli bir dil olduğu için kelimeleri ilk 5 harfe kısaltıyorum ("kişisel", "kişiye", "kişinin" aynı kökte buluşsun diye). Gerçek bir kök bulucu değil ama bağımlılık istemiyor.
3. İki sıralama **RRF** (Reciprocal Rank Fusion) ile birleşiyor. Skorları değil sıraları birleştirdiği için kosinüs ile BM25'in farklı ölçeklerde olması sorun olmuyor.
4. İlk 20 aday bir **cross-encoder** (varsayılan `BAAI/bge-reranker-v2-m3`) ile soruyla birlikte tek tek okunup yeniden sıralanıyor, ilk 5'i alınıyor.
5. Bu parçalar ve soru DeepSeek'e gidiyor. Model sadece verilen parçalardan cevap yazıyor ve her bilginin yanına `[Parça N]` diye kaynak koyuyor. Cevap parçalarda yoksa "bulamadım" demesi isteniyor.

Neden hibrit? Dense arama "başvuru süresi" diye sorunca "otuz gün içinde cevap verilir" cümlesini bulabiliyor ama "VERBİS" ya da "m.13" gibi tam eşleşmesi gereken şeylerde şaşırabiliyor. BM25 tam tersi. İkisini birleştirmek genelde ikisinden de iyi çıkıyor, ama bunu kendi verinde ölçmek lazım (aşağıda).

Notebook'ta bir de parçaların 3 boyutlu haritası var: sorunu yazınca soru, en yakın parçalar ve cevap aynı grafikte görünüyor, cevabın hangi cümlelerden çıktığı sarı işaretle gösteriliyor. Retrieval'ın nerede şaştığını görmek için yapmıştım.

## Kurulum

```bash
git clone https://github.com/gasim-bayramov-data/mevzuat-asistani.git
cd mevzuat-asistani
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # sonra .env içine DeepSeek anahtarını yaz
```

İlk çalıştırmada modeller internetten iniyor: embedding modeli birkaç yüz MB, reranker yaklaşık 2 GB. Reranker CPU'da yavaş. İstemezsen `--rerank-yok` ile hiç yüklenmez.

## Kullanım

```bash
# hazır KVKK özetlerini indeksle
python src/indeksle.py data/kvkk_maddeler.jsonl

# ya da kendi PDF'ini
python src/indeksle.py sozlesme.pdf

# soru sor (hibrit + rerank)
python src/sor.py

# farklı modlar
python src/sor.py --mod dense
python src/sor.py --mod sparse
python src/sor.py --rerank-yok

# API anahtarı olmadan sadece hangi parçaların bulunduğuna bak
python src/sor.py --sadece-ara
```

`sor.py` her sonucun yanında parçanın dense ve BM25 sıralamasını da yazıyor, hibritin neden o parçayı seçtiğini görmek kolay oluyor.

Notebook için `notebooks/mevzuat_asistani.ipynb` dosyasını Colab'da ya da Jupyter'de aç. Colab'da anahtarı sol taraftaki "Secrets" bölümüne `DEEPSEEK_API_KEY` adıyla ekleyebilirsin.

## Başarıyı ölçmek

```bash
# sadece retrieval, 4 modu karşılaştırır, API anahtarı gerekmez
python src/degerlendir.py

# cevap kalitesi de (DeepSeek anahtarı gerekir), LLM hakem ve JSON çıktısıyla
python src/degerlendir.py --cevap --hakem --kaydet
```

Notebook'un son hücresi aynı işi yüklediğin PDF için yapıyor. Orada doğru kaynak parça id ile değil, parçada geçmesi gereken bir **ifadeyle** tanımlanıyor, böylece her belgeye uygulanabiliyor. Hücre önce test setini denetliyor (ifade PDF'te yok mu, soruda sızıyor mu, çok mu gevşek), sonra dört modu k=1 ve k=3 için soru türüne göre (tam eşleşme, parafraz, sözcük uyuşmazlığı, çok parçalı) karşılaştırıyor ve cevap kalitesini ölçüyor.

**Retrieval** için aynı sorular dense, sparse, hibrit ve hibrit+rerank ile çalıştırılıyor:

| metrik | ne ölçüyor |
|---|---|
| hit@k | beklenen kaynaklardan en az biri ilk k içinde mi |
| recall@k | beklenen kaynakların kaçı ilk k içinde (`q16` gibi 3 maddeli sorularda asıl bu önemli) |
| MRR | doğru kaynak kaçıncı sırada, ne kadar yukarıdaysa o kadar iyi |

**Cevap** için (`--cevap`):

| metrik | ne ölçüyor |
|---|---|
| atıf precision / recall | cevaptaki `[Parça N]` atıfları doğru maddeleri gösteriyor mu |
| bilgi kapsaması | beklenen cevabın anahtar kelimeleri cevapta geçiyor mu. Kaba bir ölçü, "otuz" ile "30" yazılırsa kaçırır |
| doğru red oranı | kapsam dışı soruda (`q13`) uydurmak yerine "bulamadım" diyor mu |
| hakem puanı | LLM, cevabı referans cevapla karşılaştırıp 0 / 0.5 / 1 veriyor. Hakem de bir model, tek başına kesin doğru sayma |

Bir uyarı: veri setinde 12 parça var. Bu kadar küçük bir havuzda dört modun hepsi iyi çıkabilir, farkı görmek için `data/mevzuat_indir.py` ile birkaç kanunun tam metnini indirip öyle ölçmek gerekiyor. Soru seti de 16 soru, çıkan sayılara fazla anlam yükleme.

### Değerlendirme durumu

Değerlendirme altyapısı hazır (`src/degerlendir.py` ve notebook'un son hücresi) ama temiz bir veriyle ölçüm yapmadım. İlk denemeyi, cevap anahtarı içeren bir PDF üzerinde yaptığım için sonuçlar güvenilir değildi (model cevabında test tablosundan atıf yapıyordu) ve bu yüzden burada paylaşmıyorum. Ayrıca reranker o denemede çalışmadı, yani `hibrit + rerank` satırı hiç ölçülmedi.

Sıradaki iş: resmî KVKK metniyle (mevzuat.gov.tr) ölçüm yapıp sonuçları, sınırlarıyla birlikte buraya eklemek. O zamana kadar hibrit aramanın ya da reranker'ın dense aramadan iyi olduğuna dair bir iddiam yok. Bunu sen de kendi belgenle ölçebilirsin.

### Testler

Gerçek model indirmeden çalışan testler var (sahte encoder ve reranker kullanıyorlar, mantığı sınıyorlar, model kalitesini değil):

```bash
python -m unittest discover -s tests -v
```

Aynı testler GitHub'da her push ve pull request'te otomatik çalışıyor (`.github/workflows/test.yml`).

## Klasörler

```
src/
  arama.py          BM25, RRF ve Retriever (dense + sparse + rerank)
  metrikler.py      hit/recall/MRR, atıf doğruluğu, bilgi kapsaması
  degerlendir.py    değerlendirme betiği
  ortak.py          modeller, parçalama, indeks kaydı, cevap üretimi
  indeksle.py       PDF ya da jsonl -> indeks
  sor.py            terminalden soru sorma
notebooks/          PDF yükleyip 3B harita ile deneme yapılan, başarı testi hücresi de içeren notebook
tests/              birim ve uçtan uca testler
data/
  kvkk_maddeler.jsonl   KVKK'dan 12 madde, özet hâlinde
  soru_cevap.jsonl      16 soruluk deneme seti (biri kapsam dışı)
  mevzuat_indir.py      resmî metinleri mevzuat.gov.tr'den indirip maddelere böler
docs/veri_seti.pdf   veri setinin okunabilir hâli (içinde cevap anahtarı var, test belgesi değil)
.github/workflows/  testleri her push'ta çalıştıran CI
```

## Veri seti hakkında

**`docs/veri_seti.pdf` dosyasını test belgesi olarak yükleme.** İçinde soru-cevap tablosu, yani cevap anahtarı var. Sistem cevabı madde metni yerine bu tablodan üretir ve sonuçlar olduğundan iyi görünür. Ölçüm için resmî KVKK PDF'ini mevzuat.gov.tr'den indir.

`kvkk_maddeler.jsonl` içindeki metinler resmî metin değil, kendi cümlelerimle yazılmış özetler. Hızlıca denemek için yeterli ama ciddi bir şey yapacaksan `data/mevzuat_indir.py` ile resmî metni çekmeni öneririm:

```bash
python data/mevzuat_indir.py
python src/indeksle.py mevzuat_maddeler.jsonl
```

Bu script'i kendi bilgisayarımda tam olarak deneyemedim. mevzuat.gov.tr'nin PDF adresi değişmiş olabilir, çalışmazsa PDF'leri elle indirip `pdf_klasoru/6698.pdf` gibi adlandırman yeterli. Not: `soru_cevap.jsonl` sadece `kvkk_maddeler.jsonl` içindeki id'lere (`6698-m13` gibi) göre yazıldı, tam metinle değerlendirmek için kaynak id'lerinin eşleştiğinden emin ol.

KVKK'nın 6. ve 9. maddeleri 2024'te 7499 sayılı Kanunla değişti, o iki maddede özetime güvenme.

## Bilinen eksikler

- Parçalama satır satır ve karakter sayısına göre yapılıyor, madde sınırlarını bilmiyor. Uzun maddeler ikiye bölünüyor. Madde madde parçalamak muhtemelen en büyük kazanç olur.
- BM25'teki "ilk 5 harf" yöntemi kaba. "kayıt" ve "kayıtsız" gibi farklı anlamlı kelimeleri birleştirebiliyor. Zemberek gibi bir morfolojik analiz daha doğru olur.
- RRF'deki `k=60` ve dense/sparse ağırlıkları (1:1) ayarlanmadı, makaledeki varsayılanı kullandım.
- Reranker'ı sadece ilk 20 adaya uyguluyorum. Doğru parça dense ve BM25'in ikisinde de 20'nin dışında kalırsa reranker bir şey yapamaz.
- Reranker ağır. Gerçek zamanlı kullanımda gecikme gözle görülür, küçük bir çok dilli reranker denemeye değer.
- Embedding modeli küçük bir çok dilli model. Hukuk dilinde zorlanabiliyor, `bge-m3` ya da `multilingual-e5` denemeye değer.
- Hakem puanı tek bir LLM'e bağlı, kendi cevaplarına kayırma yapabilir. Önemli bir karar için elle de bakmak lazım.
- Notebook'taki harita tek belge için düşünüldü, yüzlerce parçada kalabalıklaşıyor.

## Ayarlar

| Değişken | Varsayılan |
|---|---|
| `DEEPSEEK_API_KEY` | yok, zorunlu |
| `LLM_MODEL` | `deepseek-flash` |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` |
| `KOK_UZUNLUGU` | `5` (BM25 için kelime kısaltma, `0` kapatır) |
| `INDEKS_KLASORU` | `data/index` |

Model adı DeepSeek tarafında değişirse `LLM_MODEL` ile ezebilirsin.

## Lisans

MIT. Kanun ve yönetmelik metinleri telif koruması dışındadır (5846 sayılı FSEK m.31).
