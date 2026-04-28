"""
train_component.py — Bileşen Sınıflandırma Eğitimi
===================================================
Görev: Her cümle/EDU → Claim / Evidence / Other

Desteklenen modeller:
  - modernbert : artiwise-ai/modernbert-base-tr-uncased
  - roberta    : TURKCELL/roberta-base-turkish-uncased

Kullanım:
  python src/train_component.py --model modernbert
  python src/train_component.py --model roberta
  python src/train_component.py --model modernbert --epochs 10 --lr 3e-5
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import evaluate

# Proje kök dizinini Python path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_utils import COMPONENT_LABELS, COMPONENT_LABELS_INV, prepare_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Model Kataloğu
# ──────────────────────────────────────────────
MODEL_MAP = {
    "modernbert": "artiwise-ai/modernbert-base-tr-uncased",
    "roberta":    "TURKCELL/roberta-base-turkish-uncased",
}

# ──────────────────────────────────────────────
# Dataset Sınıfı
# ──────────────────────────────────────────────
class ComponentDataset(Dataset):
    """
    Her satır → tokenize edilmiş metin + etiket.
    max_length: Türkçe cümleler genellikle 128 token'dan kısa.
    """
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 128):
        self.texts  = df["text"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            truncation=True,
            padding=False,  # DataCollatorWithPadding dinamik padding yapar
        )
        encoding["labels"] = self.labels[idx]
        return encoding


# ──────────────────────────────────────────────
# Metrik Hesaplama
# ──────────────────────────────────────────────
metric_f1  = evaluate.load("f1")
metric_acc = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    f1_macro = metric_f1.compute(
        predictions=predictions,
        references=labels,
        average="macro",
    )["f1"]

    f1_per_class = metric_f1.compute(
        predictions=predictions,
        references=labels,
        average=None,
        labels=list(COMPONENT_LABELS.values()),
    )["f1"]

    acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]

    result = {
        "f1_macro": round(f1_macro, 4),
        "accuracy": round(acc, 4),
    }
    
    label_names = list(COMPONENT_LABELS.keys())
    for i, label_name in enumerate(label_names):
        result[f"f1_{label_name.lower()}"] = round(float(f1_per_class[i]), 4)
        
    return result


# ──────────────────────────────────────────────
# Ana Eğitim Fonksiyonu
# ──────────────────────────────────────────────
def train_component_classifier(
    model_key:  str  = "modernbert",
    data_dir:   str  = "data/processed",
    raw_dir:    str  = "data/raw",
    output_dir: str  = None,
    epochs:     int  = 5,
    lr:         float = 2e-5,
    batch_size: int  = 16,
    max_length: int  = 128,
    warmup_ratio: float = 0.1,
):
    """
    model_key: "modernbert" veya "roberta"
    data_dir: işlenmiş CSV'lerin bulunduğu yer (yoksa otomatik oluşturulur)
    """
    # ---- Model adı ----
    if model_key not in MODEL_MAP:
        raise ValueError(f"Geçersiz model: '{model_key}'. Seçenekler: {list(MODEL_MAP.keys())}")
    model_name = MODEL_MAP[model_key]

    # ---- Çıktı dizini ----
    if output_dir is None:
        output_dir = os.path.join("models", model_key, "component")
    os.makedirs(output_dir, exist_ok=True)

    # ---- Veri hazırlama (yoksa otomatik çalıştır) ----
    train_path = os.path.join(data_dir, "component_train.csv")
    if not os.path.exists(train_path):
        logger.info("İşlenmiş veri bulunamadı — data_utils çalıştırılıyor...")
        prepare_all(raw_dir, data_dir)

    train_df = pd.read_csv(os.path.join(data_dir, "component_train.csv"))
    val_df   = pd.read_csv(os.path.join(data_dir, "component_val.csv"))
    test_df  = pd.read_csv(os.path.join(data_dir, "component_test.csv"))

    logger.info(f"Eğitim seti: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ---- Tokenizer & Model ----
    logger.info(f"Model yükleniyor: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(COMPONENT_LABELS),
        id2label=COMPONENT_LABELS_INV,
        label2id=COMPONENT_LABELS,
    )

    # ---- Dataset ----
    train_dataset = ComponentDataset(train_df, tokenizer, max_length)
    val_dataset   = ComponentDataset(val_df,   tokenizer, max_length)
    test_dataset  = ComponentDataset(test_df,  tokenizer, max_length)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ---- Training Arguments ----
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        warmup_ratio=warmup_ratio,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",  # W&B kullanmak isterseniz "wandb" yazın
        seed=42,
        fp16=torch.cuda.is_available(),
    )

    # ---- Trainer ----
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ---- Eğitim ----
    logger.info("🚀 Eğitim başlıyor...")
    trainer.train()

    # ---- Test Değerlendirmesi ----
    logger.info("📊 Test seti değerlendiriliyor...")
    test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
    logger.info(f"Test sonuçları: {test_results}")

    # ---- Modeli Kaydet ----
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"✅ Model '{output_dir}' klasörüne kaydedildi.")

    # ---- Sonuçları JSON'a Kaydet ----
    results = {
        "model_key":     model_key,
        "model_name":    model_name,
        "task":          "component_classification",
        "trained_at":    datetime.now().isoformat(),
        "hyperparams": {
            "epochs":     epochs,
            "lr":         lr,
            "batch_size": batch_size,
            "max_length": max_length,
        },
        "test_results": test_results,
        "label_map":    COMPONENT_LABELS,
    }
    results_path = os.path.join("results", f"{model_key}_component_results.json")
    os.makedirs("results", exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Sonuçlar '{results_path}' dosyasına kaydedildi.")

    return results


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bileşen Sınıflandırıcı Eğitimi")
    parser.add_argument("--model",      type=str,   default="modernbert",
                        choices=list(MODEL_MAP.keys()), help="Kullanılacak model")
    parser.add_argument("--data-dir",   type=str,   default="data/processed")
    parser.add_argument("--raw-dir",    type=str,   default="data/raw")
    parser.add_argument("--output-dir", type=str,   default=None)
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int,   default=16)
    parser.add_argument("--max-length", type=int,   default=128)
    args = parser.parse_args()

    train_component_classifier(
        model_key=args.model,
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
