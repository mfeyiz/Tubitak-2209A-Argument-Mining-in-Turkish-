"""
predict.py — Türkçe Argüman Analizi (Tahmin Modülü)
=====================================================
Eğitilmiş ModernBERT veya RoBERTa modelini kullanarak
bir Türkçe metni analiz eder.

Döndürür:
  {
    "text":      "orijinal metin",
    "claims":    ["iddia cümlesi..."],
    "evidences": ["kanıt cümlesi..."],
    "others":    ["diğer cümle..."],
    "relations": [
      {"claim": "...", "evidence": "...", "relation": "support", "confidence": 0.92}
    ]
  }

Kullanım — Python'dan import:
  from src.predict import ArgumentMiner
  miner = ArgumentMiner(model="modernbert")
  result = miner.analyze("Metin buraya...")

Kullanım — Komut satırı:
  python src/predict.py --model modernbert --text "Metin buraya..."
  python src/predict.py --model roberta --file metin.txt
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_utils import (
    COMPONENT_LABELS_INV,
    RELATION_LABELS_INV,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Basit Cümle Bölücü (Türkçe için)
# ──────────────────────────────────────────────
def split_into_sentences(text: str) -> List[str]:
    """
    Metni cümlelere böler.
    Türkçe için nokta, ünlem, soru işareti sonrası büyük harf veya satır sonu.
    İsteğe bağlı: NLTK veya spaCy kullanabilirsiniz.
    """
    import re
    # Nokta/ünlem/soru + boşluk + büyük harf ya da satır sonu
    pattern = r'(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ])'
    sentences = re.split(pattern, text.strip())
    # Çok kısa cümleleri filtrele
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences


# ──────────────────────────────────────────────
# ArgumentMiner Sınıfı
# ──────────────────────────────────────────────
class ArgumentMiner:
    """
    Türkçe metni argüman bileşenlerine ve ilişkilerine ayıran ana sınıf.

    Parametreler:
      model      : "modernbert" veya "roberta"
      model_dir  : Model klasörlerinin üst dizini (varsayılan: "models")
      device     : "cpu", "cuda", veya None (otomatik algılama)

    Örnek:
      miner = ArgumentMiner(model="modernbert")
      result = miner.analyze("Uzaktan eğitim faydalıdır. Öğrenciler zaman kazanır.")
    """

    def __init__(
        self,
        model:     str = "modernbert",
        model_dir: str = "models",
        device:    Optional[str] = None,
    ):
        self.model_key = model
        self.model_dir = model_dir

        # Cihaz seçimi
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        logger.info(f"Cihaz: {self.device}")

        # Modelleri yükle
        self._load_models()

    def _load_models(self):
        """Component ve Relation modellerini yükler."""
        comp_dir = os.path.join(self.model_dir, self.model_key, "component")
        rel_dir  = os.path.join(self.model_dir, self.model_key, "relation")

        if not os.path.exists(comp_dir):
            raise FileNotFoundError(
                f"Component modeli bulunamadı: '{comp_dir}'\n"
                f"Önce şunu çalıştırın:\n"
                f"  python src/train_component.py --model {self.model_key}"
            )
        if not os.path.exists(rel_dir):
            raise FileNotFoundError(
                f"Relation modeli bulunamadı: '{rel_dir}'\n"
                f"Önce şunu çalıştırın:\n"
                f"  python src/train_relation.py --model {self.model_key}"
            )

        logger.info(f"Component modeli yükleniyor: {comp_dir}")
        self.comp_tokenizer = AutoTokenizer.from_pretrained(comp_dir)
        self.comp_model = AutoModelForSequenceClassification.from_pretrained(comp_dir).to(self.device)
        self.comp_model.eval()

        logger.info(f"Relation modeli yükleniyor: {rel_dir}")
        self.rel_tokenizer = AutoTokenizer.from_pretrained(rel_dir)
        self.rel_model = AutoModelForSequenceClassification.from_pretrained(rel_dir).to(self.device)
        self.rel_model.eval()

        logger.info("✅ Her iki model başarıyla yüklendi.")

    def _classify_components(
        self,
        sentences: List[str],
        max_length: int = 128,
    ) -> List[Dict]:
        """Her cümleyi Claim / Evidence / Other olarak sınıflandırır."""
        if not sentences:
            return []

        enc = self.comp_tokenizer(
            sentences,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.comp_model(**enc).logits
            probs  = F.softmax(logits, dim=-1)

        results = []
        for i, sentence in enumerate(sentences):
            pred_id   = torch.argmax(probs[i]).item()
            pred_name = COMPONENT_LABELS_INV[pred_id]
            confidence = probs[i][pred_id].item()
            results.append({
                "text":       sentence,
                "label":      pred_name,
                "confidence": round(confidence, 4),
            })
        return results

    def _classify_relations(
        self,
        sources:   List[str],
        targets:   List[str],
        max_length: int = 256,
    ) -> List[Dict]:
        """
        Her (kaynak, hedef) çifti için RST ilişkisi tahmin eder.
        """
        if not sources or not targets:
            return []

        results = []
        for src in sources:
            for tgt in targets:
                if src == tgt:
                    continue
                
                enc = self.rel_tokenizer(
                    tgt, src,
                    max_length=max_length,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)

                with torch.no_grad():
                    logits = self.rel_model(**enc).logits
                    probs  = F.softmax(logits, dim=-1)

                pred_id   = torch.argmax(probs[0]).item()
                pred_name = RELATION_LABELS_INV[pred_id]
                confidence = probs[0][pred_id].item()

                # 'None' ilişkilerini varsayılan olarak dahil ediyoruz
                results.append({
                    "source":     src,
                    "target":     tgt,
                    "relation":   pred_name,
                    "confidence": round(confidence, 4),
                })
        return results

    def analyze(
        self,
        text:              str,
        min_confidence:    float = 0.5,
        include_none_rel:  bool  = False,
    ) -> Dict:
        """
        Ana analiz fonksiyonu. Tek çağrıyla tüm pipeline'ı çalıştırır.

        Parametreler:
          text            : Analiz edilecek Türkçe metin
          min_confidence  : Bu değerin altındaki tahminler 'other' olarak işaretlenir
          include_none_rel: True ise 'none' ilişkileri de sonuçlara eklenir

        Döndürür:
          {
            "text":      "...",
            "model":     "modernbert",
            "claims":    [...],
            "evidences": [...],
            "others":    [...],
            "relations": [...]
          }
        """
        # 1) Metni cümlelere böl
        sentences = split_into_sentences(text)
        if not sentences:
            return {"error": "Metinde işlenebilir cümle bulunamadı.", "text": text}

        # 2) Bileşen sınıflandırma
        components = self._classify_components(sentences)

        claims     = [c["text"] for c in components if c["label"] == "Claim"      and c["confidence"] >= min_confidence]
        premises   = [c["text"] for c in components if c["label"] == "Premise"    and c["confidence"] >= min_confidence]
        background = [c["text"] for c in components if c["label"] == "Background" and c["confidence"] >= min_confidence]
        others     = [c["text"] for c in components if c["label"] == "Other"      or  c["confidence"] < min_confidence]

        # 3) İlişki tahmini (Tüm Claim ve Premise çiftleri arasında)
        argumentative_nodes = claims + premises
        relations_raw = self._classify_relations(argumentative_nodes, argumentative_nodes)

        if not include_none_rel:
            relations = [r for r in relations_raw if r["relation"] != "None"]
        else:
            relations = relations_raw

        return {
            "text":       text,
            "model":      self.model_key,
            "sentences":  len(sentences),
            "claims":     claims,
            "premises":   premises,
            "background": background,
            "others":     others,
            "relations":  relations,
            # Hızlı özet
            "summary": {
                "n_claims":      len(claims),
                "n_premises":    len(premises),
                "n_Evidence":    sum(1 for r in relations if r["relation"] == "Evidence"),
                "n_Justify":     sum(1 for r in relations if r["relation"] == "Justify"),
                "n_Antithesis":  sum(1 for r in relations if r["relation"] == "Antithesis"),
                "n_Concession":  sum(1 for r in relations if r["relation"] == "Concession"),
                "n_Rebuttal":    sum(1 for r in relations if r["relation"] == "Rebuttal"),
            }
        }


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Türkçe Argüman Analizi")
    parser.add_argument("--model",     type=str, default="modernbert",
                        choices=["modernbert", "roberta"])
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--text",      type=str, default=None,
                        help="Analiz edilecek metin (tırnak içinde)")
    parser.add_argument("--file",      type=str, default=None,
                        help="Analiz edilecek metin dosyası (.txt)")
    parser.add_argument("--min-conf",  type=float, default=0.5)
    parser.add_argument("--include-none", action="store_true",
                        help="'none' ilişkilerini de göster")
    args = parser.parse_args()

    # Metin kaynağı
    if args.text:
        text = args.text
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        # Demo metni
        text = (
            "Uzaktan eğitim yaklaşımı doğru tasarlanırsa toplum için yararlı olabilir. "
            "Özellikle ulaşım sorunu yaşayan öğrenciler için derslere erişim daha kolay hâle geliyor. "
            "Ancak evinde uygun internet olmayan öğrenciler geride kalabiliyor."
        )
        print("Demo metin kullanılıyor.\n")

    miner = ArgumentMiner(model=args.model, model_dir=args.model_dir)
    result = miner.analyze(text, min_confidence=args.min_conf,
                            include_none_rel=args.include_none)

    print(json.dumps(result, ensure_ascii=False, indent=2))
