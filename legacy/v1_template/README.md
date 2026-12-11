> **Arşiv:** Bu, v1 şablon-veri hattının eski README dosyasıdır. Komutlar `legacy/v1_template/` klasörü içinden çalıştırılmalıdır (`cd legacy/v1_template`). Ana hat için kök dizindeki README dosyasına bakın.


# AI-based Detection of Argument Structures and Relations in Turkish

**TÜBİTAK 2209-A Araştırma Projesi** — Yapay Zeka ile Türkçedeki Argüman Yapılarının ve Aralarındaki İlişkilerin Tespiti

---

## 🗂️ Proje Yapısı

```
bitirmeson/
├── data/
│   ├── raw/          ← Veri dosyalarınız buraya (yeni JSON ekleyin)
│   └── processed/    ← Otomatik oluşturulur (silmeyin)
│
├── notebooks/        ← Google Colab'da açın ve çalıştırın
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_modernbert.ipynb
│   ├── 03_train_roberta.ipynb
│   └── 04_compare_results.ipynb
│
├── src/              ← Python kaynak kodları
│   ├── data_utils.py      (veri hazırlama)
│   ├── train_component.py (bileşen eğitimi)
│   ├── train_relation.py  (ilişki eğitimi)
│   ├── evaluation.py      (değerlendirme)
│   ├── predict.py         (tahmin)
│   └── export_model.py    (dışa aktarma)
│
├── models/           ← Eğitilen modeller (otomatik oluşturulur)
├── results/          ← Sonuçlar ve karşılaştırma raporları
├── retrain.sh        ← Yeniden eğitim için tek komut
└── requirements.txt  ← Python paket listesi
```

---

## 🚀 Hızlı Başlangıç (Google Colab)

1. Bu klasörü Google Drive'ınıza yükleyin
2. `notebooks/01_data_exploration.ipynb` → Colab'da açın
3. `PROJECT_DIR` satırını kendi Drive yolunuzla değiştirin
4. Tüm hücreleri sırayla çalıştırın
5. `02_train_modernbert.ipynb` ve `03_train_roberta.ipynb` ile eğitin
6. `04_compare_results.ipynb` ile karşılaştırma yapın

---

## 📥 Yeni Veri Nasıl Eklenir?

### Adım 1 — JSON formatını koruyun

Yeni verileriniz şu formatta olmalı:

```json
[
  {
    "id": 101,
    "data": {
      "text": "Tam paragraf metni buraya gelecek.",
      "claim": [
        {"id": "c1", "text": "İddia cümlesi.", "label": "claim"}
      ],
      "Evidence": [
        {"id": "e1", "text": "Destekleyen kanıt.", "label": "evidence"},
        {"id": "e2", "text": "Çürüten kanıt.", "label": "evidence"}
      ],
      "support": [{"from": "e1", "to": "c1"}],
      "attack":  [{"from": "e2", "to": "c1"}],
      "topic": "konu başlığı",
      "other": [],
      "type": "opinion_forum",
      "link": ""
    }
  }
]
```

### Adım 2 — Dosyayı koyun

Yeni `.json` dosyanızı `data/raw/` klasörüne kopyalayın.
Birden fazla dosya olabilir — hepsi otomatik birleştirilir.

### Adım 3 — Yeniden eğitin

```bash
bash retrain.sh
```

Bu kadar! Script her şeyi otomatik yapar.

---

## 🧪 Sentetik Veri Üretim Hattı

Eski şablon üreticilerinin yerine, önce argüman yapısını örnekleyen, sonra LLM ile doğal Türkçe yazdıran,
kısayol kırıcı artırım yapan ve sızıntıyı önleyen bir hat eklendi (`src/synth/`). Ayrıntılar: [`docs/SENTETIK_VERI_HATTI.md`](docs/SENTETIK_VERI_HATTI.md).

```bash
python -m src.synth.pipeline --backend anthropic --n 500 --out data/synthetic/claude_v1 --verify --augment dropout,counterfactual
python -m src.synth.pipeline --backend openai_compat --preset deepseek --n 500 --out data/synthetic/deepseek_v1 --verify
python src/data_utils.py data/raw data/processed data/synthetic   # sentetik yalnızca eğitim setine
```

Model geliştirme yol haritası ve ontoloji/nöro-sembolik araştırma: [`docs/SOTA_YOL_HARITASI_ve_NOROSEMBOLIK_ARASTIRMA.md`](docs/SOTA_YOL_HARITASI_ve_NOROSEMBOLIK_ARASTIRMA.md).

---

## 🔬 Pipeline Mimarisi

```
Ham Metin
    │
    ▼
[Aşama 1] Bileşen Sınıflandırma
    Claim / Evidence / Other
    │
    ▼
[Aşama 2] İlişki Tahmini (Cross-Encoder)
    Support / Attack / None
    │
    ▼
Yapılandırılmış Argüman Grafiği (JSON)
```

### İki Model — Karşılaştırmalı

| Model | HuggingFace ID |
|-------|---------------|
| **ModernBERT-TR** | `artiwise-ai/modernbert-base-tr-uncased` |
| **Türkçe RoBERTa** | `TURKCELL/roberta-base-turkish-uncased` |

Her iki model aynı veriyle eğitilir, sonuçları `results/comparison_report.html`'de karşılaştırılır.

---

## 🎯 Performans Hedefleri

| Hedef | Görev | Metrik |
|-------|-------|--------|
| **H2** | Bileşen Sınıflandırma | Macro-F1 ≥ 0.70 |
| **H3** | İlişki Tahmini | Macro-F1 ≥ 0.65 |

> **Not:** 100 örnekle bu hedeflerin altında kalmak normaldir.
> Veri seti büyüdükçe performans artacaktır.

---

## 💻 Başka Projelerde Kullanım

Modeli başka bir projeye (ör. Chrome eklentisi) taşımak için:

```python
from src.predict import ArgumentMiner

miner = ArgumentMiner(model="modernbert")  # veya "roberta"
result = miner.analyze("Analiz edilecek Türkçe metin...")

print(result["claims"])    # İddiaları göster
print(result["evidences"]) # Kanıtları göster
print(result["relations"]) # İlişkileri göster (support/attack)
```

Modeli ZIP olarak dışa aktarmak için:
```bash
python src/export_model.py --model modernbert --format zip
```

---

## 📦 Teknoloji Yığını

- **Python** 3.10+
- **HuggingFace Transformers** ≥ 4.50
- **PyTorch** ≥ 2.1
- **Google Colab Pro** (GPU erişimi için)
- **scikit-learn** (değerlendirme metrikleri)

---

## 📄 Lisans

Bu proje TÜBİTAK 2209-A kapsamında geliştirilmektedir.
Açık lisans altında yayınlanacaktır.
