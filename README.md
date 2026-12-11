# Türkçe Argüman Madenciliği — Model Geliştirme ve Araştırma

Türkçe metinlerde **argüman bileşenlerini** (iddia / öncül / diğer) ve aralarındaki **ilişkileri** (destek / saldırı / yok) bulan modellerin geliştirildiği araştırma reposu.

Bu repo yalnızca veri, eğitim, değerlendirme ve araştırma içindir. Modelleri kullanan çok ajanlı münazara platformu (Logos) ayrı bir repoda duruyor:
**➡️ [mfeyiz/Debate-MultiAgent](https://github.com/mfeyiz/Debate-MultiAgent)**

---

## Klasör düzeni

```
.
├── pipeline/                 ← ANA HAT (Logos'tan taşınan v5 hattı)
│   ├── scripts/
│   │   ├── generate_dataset_v5.py   1) LLM'lerle paragraf üretimi (OpenRouter)
│   │   ├── consensus_label.py       2) iki LLM yargıçla ortak (2/3) etiketleme
│   │   ├── build_gold_holdout.py    holdout seti (eğitimde olmayan üretici + konular)
│   │   ├── eval_external.py         insan etiketli dış veri setinde değerlendirme
│   │   └── argmine_common.py        ortak OpenRouter/JSON yardımcıları
│   └── gold/
│       ├── build_v5_dataset.py      3) etiketli paragraflardan bileşen/ilişki örnekleri
│       ├── train_gold_v2_sentence_component_classifier.py   4a) bileşen modeli
│       ├── train_gold_v2_relation_classifier.py             4b) ilişki modeli
│       └── *_quality_policy.py, quality_training_examples.py   kalite kuralları
├── data/        (git'te YOK — aşağıya bakın)
├── models/      (git'te YOK — aşağıya bakın)
├── docs/                     yol haritası, sentetik veri notları
├── legacy/v1_template/       ESKİ v1 hattı (şablon veri + src/synth iskeleti), arşiv
└── requirements.txt
```

## Veri ve modeller git'te değil

Repo herkese açık. Veri setlerinde web'den toplanmış metinler var ve model dosyaları ~1,2 GB. Bu yüzden `data/` ve `models/` klasörleri `.gitignore` ile dışarıda tutuluyor ve yalnızca yerel diskte duruyor. Yedeklerini ayrıca almak gerekiyor.

```
data/
├── v5/                  KULLANILAN eğitim verisi (775 paragraf → 3808 bileşen, 2623 ilişki çifti)
├── quality/             KULLANILAN zor örnekler (eğitime eklenir)
├── holdout/             KULLANILAN holdout: eval_holdout_scenarios_v2.json
├── external/            KULLANILAN dış değerlendirme: etiketli_veri_seti.json (419 gerçek web metni)
└── arsiv/               KULLANILMAYAN her şey (hiçbiri silinmedi)
    ├── logos_git_gecmisi/      Logos git geçmişindeki eski veri dosyaları (final_veri_seti, eski holdout, gold v2/v3…)
    ├── v1_template_gecmisi/    bu reponun geçmişindeki şablon verileri (100 / 300 / 2000 örnek) ve sonuçlar
    └── yerel_veri_setleri/     ~/Desktop/Debate-Archive yedeğinden toplanan kopyalar

models/
├── component_classifier/final/   bileşen modeli (2026-05-20, ağırlıklı)
├── relation_classifier/final/    ilişki modeli  (2026-05-20, ağırlıklı)
├── candidate/                    eğitimden çıkan aday model buraya yazılır
├── NOTLAR.txt
└── arsiv/                        v8 meta verileri ve eski sürümlerin config/tokenizer dosyaları
```

> ⚠️ **Ağırlığı olan tek model 2026-05-20 tarihli.** Bu model, Logos'un Git LFS geçmişinden geri alındı. Etiketleri eski şemada (claim/evidence/background). Sonraki v7 ve v8 modellerinin ağırlıkları hiçbir yerde bulunamadı. Bu modellerin yalnızca config dosyaları ve ölçümleri `models/arsiv/son_dal_2026-08-23_agirliksiz/` altında duruyor. Güncel bir model için `pipeline/gold` eğitimlerinin yeniden çalıştırılması gerekiyor.

Platformun modeli bu klasörden okuması için Logos tarafında `MODEL_BASE_DIR` bu reponun `models/` klasörüne yönlendirilir. İki repo yan yana klonlandıysa Logos bunu kendisi bulur.

## Çalıştırma

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # OPENROUTER_API_KEY (yalnızca veri üretimi/etiketleme için)

# veri (isteğe bağlı: mevcut data/v5 zaten hazır)
python pipeline/scripts/generate_dataset_v5.py
python pipeline/scripts/consensus_label.py
python pipeline/gold/build_v5_dataset.py

# eğitim → models/candidate/
python pipeline/gold/train_gold_v2_sentence_component_classifier.py
python pipeline/gold/train_gold_v2_relation_classifier.py

# dış (insan etiketli) değerlendirme → models/*/final
python pipeline/scripts/eval_external.py
```

Aday modeli platforma "terfi ettirme" (`promote_candidate_model.py`) ve platform kabul testleri Logos reposunda kalır. Bu adımlar platformun çıkarım kodunu kullanır.

## Şu anki durum (kayıtlı ölçümler)

| Değerlendirme | Bileşen macro-F1 | İlişki macro-F1 | Kaynak |
|---|---|---|---|
| v5 test bölümü (LLM verisi, konuya göre ayrılmış), v8 | 0.854 | 0.891 | `models/arsiv/son_dal_2026-08-23_agirliksiz/evaluation_metrics.json` |
| Holdout v2 (farklı üretici, 535 bileşen / 353 ilişki), v8 | 0.592 | 0.713 | aynı dosya |
| Dış insan etiketli set (`etiketli_veri_seti.json`), v7 | 0.541 | 0.416 | Logos proje notları |

Bu ölçümler ağırlıkları kayıp olan v7 ve v8 modellerine ait. Elimizdeki 2026-05-20 modeli henüz bu setlerde ölçülmedi.

Asıl sorun buradan görülüyor: LLM ile üretilen veride skor yüksek, gerçek metinde ciddi düşüş var. Sıradaki işler ve fikirler için: [`docs/SOTA_YOL_HARITASI_ve_NOROSEMBOLIK_ARASTIRMA.md`](docs/SOTA_YOL_HARITASI_ve_NOROSEMBOLIK_ARASTIRMA.md).

## Geçmiş

- **v1 (2025-11 → 2026-04):** şablonla üretilmiş 100 / 300 / 2000 örnek, ModernBERT ve RoBERTa karşılaştırması. Veri sızıntısı yüzünden skorlar yanıltıcıydı. Kod `legacy/v1_template/` altında.
- **v5 (2026-05 → 2026-08, Logos içinde):** çok-LLM üretim + yargıç etiketleme, konuya göre bölme, holdout, dış değerlendirme. 2026-12'de bu repoya taşındı ve ana hat oldu.
- Eski `Tubitak-2209A-...-Claim-Evidence-and-Support-Attack-Detection-in-Turkish` reposu (bu reponun ilk 7 commit'i) ve tarayıcı eklentisi reposu arşivlendi.

## Lisans

[LICENSE](LICENSE)
