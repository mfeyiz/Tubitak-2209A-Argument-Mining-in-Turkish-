"""
train_relation.py — İlişki Sınıflandırma Eğitimi (Cross-Encoder)
=================================================================
Görev: (Claim, Evidence) çifti → Support / Attack / None

Cross-Encoder formatı: [CLS] claim [SEP] evidence [SEP]

Desteklenen modeller:
  - modernbert : artiwise-ai/modernbert-base-tr-uncased
  - roberta    : TURKCELL/roberta-base-turkish-uncased

Kullanım:
  python src/train_relation.py --model modernbert
  python src/train_relation.py --model roberta
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import evaluate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_utils import RELATION_LABELS, RELATION_LABELS_INV, prepare_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Model Kataloğu (train_component ile aynı)
# ──────────────────────────────────────────────
MODEL_MAP = {
    "modernbert": "artiwise-ai/modernbert-base-tr-uncased",
    "roberta":    "TURKCELL/roberta-base-turkish-uncased",
}

# ──────────────────────────────────────────────
# Dataset — Cross-Encoder formatı
# ──────────────────────────────────────────────
class RelationDataset(Dataset):
    """
    Cross-Encoder: Claim ve Evidence tek input olarak birleştirilir.
    Format: tokenizer(claim, evidence) → otomatik [CLS] claim [SEP] evidence [SEP]
    max_length: 256 — iki cümle birlikte olduğu için daha uzun
    """
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 256):
        self.claims    = df["claim_text"].tolist()
        self.evidences = df["evidence_text"].tolist()
        self.labels    = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.claims)

    def __getitem__(self, idx):
        # İki metin gönderince tokenizer otomatik [CLS] text_a [SEP] text_b [SEP] formatına alır
        encoding = self.tokenizer(
            self.claims[idx],
            self.evidences[idx],
            max_length=self.max_length,
            truncation=True,
            padding=False,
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
        labels=list(RELATION_LABELS.values()),
    )["f1"]

    acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]

    result = {
        "f1_macro": round(f1_macro, 4),
        "accuracy": round(acc, 4),
    }

    label_names = list(RELATION_LABELS.keys())
    for i, label_name in enumerate(label_names):
        result[f"f1_{label_name.lower()}"] = round(float(f1_per_class[i]), 4)

    return result


# ──────────────────────────────────────────────
# Ana Eğitim Fonksiyonu
# ──────────────────────────────────────────────
def train_relation_classifier(
    model_key:    str   = "modernbert",
    data_dir:     str   = "data/processed",
    raw_dir:      str   = "data/raw",
    output_dir:   str   = None,
    epochs:       int   = 5,
    lr:           float = 2e-5,
    batch_size:   int   = 8,   # İkili input olduğu için daha küçük batch
    max_length:   int   = 256,
    warmup_ratio: float = 0.1,
):
    if model_key not in MODEL_MAP:
        raise ValueError(f"Geçersiz model: '{model_key}'. Seçenekler: {list(MODEL_MAP.keys())}")
    model_name = MODEL_MAP[model_key]

    if output_dir is None:
        output_dir = os.path.join("models", model_key, "relation")
    os.makedirs(output_dir, exist_ok=True)

    # ---- Veri hazırlama ----
    train_path = os.path.join(data_dir, "relation_train.csv")
    if not os.path.exists(train_path):
        logger.info("İşlenmiş veri bulunamadı — data_utils çalıştırılıyor...")
        prepare_all(raw_dir, data_dir)

    train_df = pd.read_csv(os.path.join(data_dir, "relation_train.csv"))
    val_df   = pd.read_csv(os.path.join(data_dir, "relation_val.csv"))
    test_df  = pd.read_csv(os.path.join(data_dir, "relation_test.csv"))

    logger.info(f"Eğitim seti: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ---- Tokenizer & Model ----
    logger.info(f"Model yükleniyor: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(RELATION_LABELS),
        id2label=RELATION_LABELS_INV,
        label2id=RELATION_LABELS,
    )

    # ---- Dataset ----
    train_dataset = RelationDataset(train_df, tokenizer, max_length)
    val_dataset   = RelationDataset(val_df,   tokenizer, max_length)
    test_dataset  = RelationDataset(test_df,  tokenizer, max_length)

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
        report_to="none",
        seed=42,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("🚀 Eğitim başlıyor...")
    trainer.train()

    logger.info("📊 Test seti değerlendiriliyor...")
    test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
    logger.info(f"Test sonuçları: {test_results}")

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"✅ Model '{output_dir}' klasörüne kaydedildi.")

    results = {
        "model_key":  model_key,
        "model_name": model_name,
        "task":       "relation_classification",
        "trained_at": datetime.now().isoformat(),
        "hyperparams": {
            "epochs":     epochs,
            "lr":         lr,
            "batch_size": batch_size,
            "max_length": max_length,
        },
        "test_results": test_results,
        "label_map": RELATION_LABELS,
    }
    results_path = os.path.join("results", f"{model_key}_relation_results.json")
    os.makedirs("results", exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Sonuçlar '{results_path}' dosyasına kaydedildi.")

    return results


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="İlişki Sınıflandırıcı Eğitimi (Cross-Encoder)")
    parser.add_argument("--model",      type=str,   default="modernbert",
                        choices=list(MODEL_MAP.keys()))
    parser.add_argument("--data-dir",   type=str,   default="data/processed")
    parser.add_argument("--raw-dir",    type=str,   default="data/raw")
    parser.add_argument("--output-dir", type=str,   default=None)
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int,   default=8)
    parser.add_argument("--max-length", type=int,   default=256)
    args = parser.parse_args()

    train_relation_classifier(
        model_key=args.model,
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
