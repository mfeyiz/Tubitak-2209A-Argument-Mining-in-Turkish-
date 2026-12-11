"""
export_model.py — Model Dışa Aktarma
=====================================
Eğitilmiş modeli başka projelerde (ör. Chrome eklentisi) kullanmak için
ZIP paketine veya ONNX formatına dönüştürür.

Kullanım:
  python src/export_model.py --model modernbert --format zip
  python src/export_model.py --model roberta    --format onnx
  python src/export_model.py --model modernbert --format both
"""

import os
import sys
import json
import shutil
import zipfile
import argparse
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 1) Model Kart Oluşturma
# ──────────────────────────────────────────────
def create_model_card(model_key: str, task: str, model_dir: str) -> Dict:
    """
    Model hakkında meta bilgi içeren bir kart oluşturur.
    Chrome eklentisi veya başka projeler bu kartı okuyarak modeli anlayabilir.
    """
    from src.data_utils import COMPONENT_LABELS, RELATION_LABELS
    MODEL_NAMES = {
        "modernbert": "artiwise-ai/modernbert-base-tr-uncased",
        "roberta":    "TURKCELL/roberta-base-turkish-uncased",
    }

    # Eğitim sonuçlarını oku (varsa)
    results_path = os.path.join("results", f"{model_key}_{task}_eval.json")
    eval_results = {}
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            eval_results = json.load(f)

    labels = COMPONENT_LABELS if task == "component" else RELATION_LABELS

    card = {
        "model_name":     f"Turkish Argument Mining — {task.capitalize()} ({model_key})",
        "base_model":     MODEL_NAMES.get(model_key, "unknown"),
        "task":           task,
        "language":       "tr",
        "created_at":     datetime.now().isoformat(),
        "labels":         labels,
        "eval_results":   eval_results,
        "usage": {
            "python": (
                f"from src.predict import ArgumentMiner\n"
                f"miner = ArgumentMiner(model='{model_key}')\n"
                f"result = miner.analyze('Metniniz buraya...')"
            ),
            "description": (
                "Türkçe metindeki argüman bileşenlerini (Claim/Evidence/Other) "
                "ve aralarındaki ilişkileri (Support/Attack) tespit eder."
            ),
        },
    }
    return card


def _create_model_card_safe(model_key: str, task: str, model_dir: str) -> dict:
    """Güvenli versiyon — import hataları yakalanır."""
    try:
        return create_model_card(model_key, task, model_dir)
    except Exception as e:
        logger.warning(f"Model kart oluşturulamadı: {e}")
        return {"model_key": model_key, "task": task, "error": str(e)}


# ──────────────────────────────────────────────
# 2) ZIP Paketi
# ──────────────────────────────────────────────
def export_as_zip(model_key: str, model_dir: str = "models", out_dir: str = "exports") -> str:
    """
    Her iki görevi (component + relation) tek bir ZIP dosyasına paketler.
    Bu ZIP'i başka projeye kopyalayıp aynen kullanabilirsiniz.
    """
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    zip_name  = os.path.join(out_dir, f"{model_key}_argument_miner_{timestamp}.zip")

    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for task in ["component", "relation"]:
            task_dir = os.path.join(model_dir, model_key, task)
            if not os.path.exists(task_dir):
                logger.warning(f"'{task_dir}' bulunamadı — atlanıyor.")
                continue

            for root, _, files in os.walk(task_dir):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    arcname = os.path.relpath(fpath, model_dir)
                    zf.write(fpath, arcname)
                    logger.info(f"  ZIP'e eklendi: {arcname}")

            # Model kartını ekle
            card = _create_model_card_safe(model_key, task, task_dir)
            card_json = json.dumps(card, ensure_ascii=False, indent=2)
            zf.writestr(f"{model_key}/{task}/model_card.json", card_json)

        # predict.py ve data_utils.py'yi de ekle (taşınabilirlik)
        for src_file in ["src/predict.py", "src/data_utils.py", "requirements.txt"]:
            if os.path.exists(src_file):
                zf.write(src_file, src_file)

        # Kullanım kılavuzu
        readme = f"""# {model_key.capitalize()} — Türkçe Argüman Madenciliği Modeli

Bu ZIP dosyası, eğitilmiş {model_key} modelini içerir.

## Kurulum
```
pip install -r requirements.txt
```

## Kullanım
```python
import sys
sys.path.insert(0, ".")  # ZIP'in açıldığı klasör

from src.predict import ArgumentMiner

miner = ArgumentMiner(model="{model_key}", model_dir="models")
result = miner.analyze("Uzaktan eğitim faydalıdır. Öğrenciler zaman kazanır.")

print(result["claims"])    # İddialar
print(result["evidences"]) # Kanıtlar
print(result["relations"]) # İlişkiler (support / attack)
```

## Klasör Yapısı
```
models/
  {model_key}/
    component/  ← Claim/Evidence/Other sınıflandırıcı
    relation/   ← Support/Attack/None ilişki tahmini
src/
  predict.py
  data_utils.py
requirements.txt
```
"""
        zf.writestr("KULLANIM_KILAVUZU.md", readme)

    size_mb = os.path.getsize(zip_name) / (1024 * 1024)
    logger.info(f"✅ ZIP oluşturuldu: {zip_name} ({size_mb:.1f} MB)")
    return zip_name


# ──────────────────────────────────────────────
# 3) ONNX Dönüştürme (Chrome Eklentisi için)
# ──────────────────────────────────────────────
def export_as_onnx(
    model_key: str,
    task:      str,
    model_dir: str = "models",
    out_dir:   str = "exports/onnx",
) -> Optional[str]:
    """
    Modeli ONNX formatına dönüştürür.
    Chrome eklentisi veya edge cihazlarda çalıştırmak için kullanılır.
    Gereksinim: pip install optimum onnx
    """
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
    except ImportError:
        logger.error("ONNX dönüştürme için 'optimum' paketini kurun: pip install optimum[onnxruntime]")
        return None

    task_dir = os.path.join(model_dir, model_key, task)
    if not os.path.exists(task_dir):
        logger.error(f"Model bulunamadı: {task_dir}")
        return None

    os.makedirs(out_dir, exist_ok=True)
    onnx_out = os.path.join(out_dir, f"{model_key}_{task}")

    logger.info(f"ONNX'e dönüştürülüyor: {task_dir} → {onnx_out}")
    ort_model = ORTModelForSequenceClassification.from_pretrained(
        task_dir,
        export=True,
    )
    ort_model.save_pretrained(onnx_out)

    tokenizer = AutoTokenizer.from_pretrained(task_dir)
    tokenizer.save_pretrained(onnx_out)

    logger.info(f"✅ ONNX modeli kaydedildi: {onnx_out}")
    return onnx_out


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
from typing import Optional, Dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Dışa Aktarma")
    parser.add_argument("--model",     type=str, default="modernbert",
                        choices=["modernbert", "roberta"])
    parser.add_argument("--format",    type=str, default="zip",
                        choices=["zip", "onnx", "both"],
                        help="Dışa aktarma formatı")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--out-dir",   type=str, default="exports")
    parser.add_argument("--task",      type=str, default="both",
                        choices=["component", "relation", "both"],
                        help="ONNX için hangi görev modeli dönüştürülsün")
    args = parser.parse_args()

    if args.format in ("zip", "both"):
        export_as_zip(args.model, args.model_dir, args.out_dir)

    if args.format in ("onnx", "both"):
        tasks = ["component", "relation"] if args.task == "both" else [args.task]
        onnx_dir = os.path.join(args.out_dir, "onnx")
        for task in tasks:
            export_as_onnx(args.model, task, args.model_dir, onnx_dir)

    print("\n✅ Dışa aktarma tamamlandı! 'exports/' klasörünü kontrol edin.")
