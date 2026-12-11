# Sentetik Veri Üretim Hattı (`src/synth/`)

> **Not (2026-12-11):** Bu hat `legacy/v1_template/src/synth/` altına taşındı. Aşağıdaki komutlar `legacy/v1_template/` klasörü içinden çalıştırılır. Ana hat artık `pipeline/` (Logos v5 hattı); bkz. kök README.

Eski üreticiler (`generate_300.py`, `generate_rst_2000.py`) sabit şablonlarla çalışıyordu. Her paragraf aynı yapıdaydı (1 iddia + 4 kanıt). Sonuçta 550 cümlenin yalnızca 132'si benzersizdi ve test cümlelerinin %97'si eğitimde birebir geçiyordu. Model anlamı değil, şablonları ve ilk kelimeleri ezberliyordu.

Bu hat üç ilkeyle tasarlandı:

1. **Önce yapı, sonra metin.** Argüman grafı olasılıksal olarak örneklenir, LLM yalnızca bu yapıyı doğal Türkçeyle yazar. Etiketler yapıdan geldiği için doğrudur ve dağılım kontrol edilebilir.
2. **Kısayolları bilinçli olarak kırmak.** Bunun için yasaklı kalıplar, ilk kelime kotası, örtük ve yanıltıcı bağlaçlar, bağlaç silme ve karşı-olgusal minimal çiftler kullanılır.
3. **Sızıntı yok.** Yakın-kopya filtresi üretilen metni gerçek veriye ve önceki koşulara karşı denetler. Sentetik veri **yalnızca eğitim setine** girer.

## Akış

```
iskelet örnekle ──► LLM ile yaz ──► yapısal/dilsel denetim ──► sembolik graf kısıtları
      │                                                                 │
      │            (opsiyonel) kör yeniden etiketleme ◄─────────────────┤
      │                                                                 ▼
      └──────────── kısayol kotası + yakın-kopya (kesin, sıralı) ──► accepted.jsonl
                                                                        │
                           bağlaç silme / karşı-olgusal çift ◄──────────┘
                                                                        ▼
                                                   synthetic.json + stats.json + manifest.json
```

| Modül | Görev |
|---|---|
| `skeleton.py` | İddia sayısı (1–3), kanıt sayısı (0–5), İ→İ ilişkileri, hedefsiz kanıt (zor `none` negatifi), destek/çürütme, bağlaç kipi (açık / ek-bağlaç / örtük / yanıltıcı), kanıt tipi, sıra, tür, üslup, yazar profili |
| `lexicon.py` | TDB/PDTB anlam sınıflarına göre Türkçe bağlaç sözlüğü (`-mesine rağmen`, `-diği için` gibi ek-bağlaçlar dahil) ve eski şablonlardan çıkarılmış yasaklı kalıplar |
| `prompts.py` | Üretim, kör doğrulama ve karşı-olgusal istemleri (Türkçe, JSON çıktılı) |
| `llm.py` | Arka uçlar: `anthropic` (Claude), `openai_compat` (DeepSeek, vLLM, Ollama…), `mock` |
| `validate.py` | Şema ve sıra, uzunluk, Türkçe, meta-sızıntı, bağlaç uyumu, **graf kısıtları** (hedef = iddia, döngü yok…), `ShortcutGuard` ilk kelime kotası |
| `dedup.py` | Karakter 5-gram Jaccard yakın-kopya indeksi (yalnızca standart kütüphane) |
| `judge.py` | Birim kimlikleri gizlenerek ikinci bir LLM ile yeniden etiketleme. Bileşen uyumu ve ilişki F1 eşiği altındaki örnekler elenir. |
| `augment.py` | `dropout`: açık bağlacı sil. `counterfactual`: kanıtı en az değişiklikle tersine çevir (destek ↔ çürütme). |
| `pipeline.py` | CLI; çok iş parçacıklı, kaldığı yerden devam edebilen, istek bütçeli üretim; istatistik raporu |

## Kurulum ve çalıştırma

```bash
# Ağsız deneme (hattı sınamak için; çıktısı eğitimde KULLANILMAZ)
python -m src.synth.pipeline --backend mock --n 30 --out data/synthetic/deneme --verify --augment dropout,counterfactual

# Claude (pip install anthropic; ANTHROPIC_API_KEY veya `ant auth login`)
python -m src.synth.pipeline --backend anthropic --n 500 --out data/synthetic/claude_v1 \
    --verify --augment dropout,counterfactual --workers 4 --max-requests 2500

# DeepSeek (pip install openai; DEEPSEEK_API_KEY)
python -m src.synth.pipeline --backend openai_compat --preset deepseek --n 500 \
    --out data/synthetic/deepseek_v1 --verify --augment dropout,counterfactual

# Yerel model (Ollama / vLLM; anahtar gerekmez)
python -m src.synth.pipeline --backend openai_compat --preset ollama --model qwen2.5:14b --n 100 --out data/synthetic/yerel_v1
```

- Anthropic arka ucu varsayılan olarak `claude-opus-5-5` modelini `effort=medium` ile kullanır. Sunucu taraflı yedek model (`fallbacks="default"`) açıktır; `--no-fallbacks` ile kapatılır.
- `--max-requests` toplam LLM çağrısını sınırlar. `--verify` örnek başına bir çağrı daha ekler, `counterfactual` ise seçilen örnek başına bir çağrı.
- Aynı `--out` ile yeniden çalıştırınca **kaldığı yerden devam eder** (`--n` hedefini yükseltmek yeterli).
- Farklı modelleri karıştırmak çeşitliliği artırır. Her koşu `data/synthetic/<ad>/` altına yazılır ve yakın-kopya filtresi diğer koşuları da hesaba katar.
- Doğrulayıcı olarak üreticiden farklı bir model seçmek önerilir (`--judge-model`). Aynı model kendi önyargısını onaylayabilir.

## Eğitime ekleme

```bash
python src/data_utils.py data/raw data/processed data/synthetic   # veya: bash retrain.sh
```

`data/synthetic/**/synthetic.json` dosyaları okunur. Doğrulama ve test setindeki bir metinle (normalize edilmiş hâliyle) çakışan sentetik satırlar atılır. Kalanlar `is_synthetic=True` sütunuyla **yalnızca eğitim** CSV'sine eklenir; doğrulama ve test daima gerçek veridir.

## Kayıt biçimi

Mevcut biçimle uyumludur (`claim`, `Evidence`, `other`, `support`, `attack`). Ek alanlar:

- `edus`: metin sırasındaki birimler. Her birimde `label`, `order`, `is_major`, `evidence_type`, `connective`, `connective_sense`, `connective_mode` ve `joins_next` (ek-bağlaçla aynı cümlede devam) bulunur. Bu alan, EDU segmentasyonu ve bağlam-farkında modeller için gereklidir.
- `synthetic`: köken bilgisi. Koşu, model, tohum, tam iskelet, uyarılar, doğrulama skoru, artırım türü ve ebeveyn kayıt burada tutulur.

## Kalite raporu (`stats.json`)

Her koşuda raporlanan değerler:

- bileşen ve ilişki dağılımı (`none` çifti ve iddia→iddia sayısı dahil)
- paragraf başına iddia ve kanıt sayısı histogramı
- bağlaç kipi, kanıt tipi ve tür dağılımı
- ilişki tipi başına **ilk kelime entropisi** ve en sık kelimenin payı (kısayol göstergesi)
- doğrulayıcı ortalamaları
- ret nedenleri
- token kullanımı

## Önerilen kullanım ve sınırlar

- Sentetik/gerçek oranı başlangıçta **≤ 2:1** olmalı. Katkı her zaman ablasyonla ölçülmeli (gerçek, gerçek+sentetik, gerçek+sentetik+artırım), değerlendirme ise **yalnızca gerçek veri** üzerinde yapılmalı.
- Artırılmış türevler ebeveynlerine çok benzer. İleride sentetik veriyle çapraz doğrulama yapılırsa `synthetic.parent` alanına göre gruplanmalı.
- `data_utils.build_relation_dataset` şu an yalnızca kanıt→iddia çiftlerini kullanıyor. Sentetik veride bulunan **iddia→iddia** ilişkileri, ilişki veri seti genişletildiğinde (yol haritası Faz 0, madde 3) kullanılabilir hâle gelecek.
- `mock` arka ucunun çıktısı yalnızca test içindir.
