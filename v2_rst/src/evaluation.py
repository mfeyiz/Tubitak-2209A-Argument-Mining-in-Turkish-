"""
evaluate.py — Model Değerlendirme ve Karşılaştırma
===================================================
Her iki modelin (ModernBERT ve RoBERTa) sonuçlarını karşılaştıran
tam değerlendirme modülü.

Üretir:
  - Confusion matrix görüntüleri
  - Per-class F1, Precision, Recall tablosu
  - Hata analizi (yanlış tahmin edilen örnekler)
  - Karşılaştırma HTML raporu

Kullanım:
  python src/evaluate.py
  python src/evaluate.py --task component
  python src/evaluate.py --task relation
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # GUI olmadan çalışabilmek için
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_utils import (
    COMPONENT_LABELS, COMPONENT_LABELS_INV,
    RELATION_LABELS, RELATION_LABELS_INV,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

MODEL_KEYS = ["modernbert", "roberta"]


# ──────────────────────────────────────────────
# 1) Test Seti Üzerinde Tahmin
# ──────────────────────────────────────────────
def predict_on_test(
    model_dir:  str,
    test_df:    pd.DataFrame,
    task:       str,  # "component" veya "relation"
    batch_size: int = 32,
) -> np.ndarray:
    """Eğitilmiş modeli yükler, test seti üzerinde tahmin yapar."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    all_preds = []

    for i in range(0, len(test_df), batch_size):
        batch = test_df.iloc[i:i + batch_size]

        if task == "component":
            texts = batch["text"].tolist()
            enc = tokenizer(texts, truncation=True, padding=True,
                            max_length=128, return_tensors="pt")
        else:  # relation — cross-encoder
            claims    = batch["claim_text"].tolist()
            evidences = batch["evidence_text"].tolist()
            enc = tokenizer(claims, evidences, truncation=True, padding=True,
                            max_length=256, return_tensors="pt")

        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())

    return np.array(all_preds)


# ──────────────────────────────────────────────
# 2) Metrikleri Hesapla
# ──────────────────────────────────────────────
def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_inv: Dict[int, str],
) -> Dict:
    labels = sorted(label_inv.keys())
    names  = [label_inv[l] for l in labels]

    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "classification_report": report,
        "macro_f1":    round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "micro_f1":    round(f1_score(y_true, y_pred, average="micro", zero_division=0), 4),
        "accuracy":    round((y_true == y_pred).mean(), 4),
    }


# ──────────────────────────────────────────────
# 3) Confusion Matrix Grafiği
# ──────────────────────────────────────────────
def plot_confusion_matrix(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    label_inv: Dict[int, str],
    title:     str,
    save_path: str,
) -> None:
    labels = sorted(label_inv.keys())
    names  = [label_inv[l] for l in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=names, yticklabels=names, ax=ax,
        linewidths=0.5, linecolor="gray",
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Tahmin Edilen", fontsize=11)
    ax.set_ylabel("Gerçek", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix kaydedildi: {save_path}")


# ──────────────────────────────────────────────
# 4) Hata Analizi
# ──────────────────────────────────────────────
def error_analysis(
    test_df:   pd.DataFrame,
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    label_inv: Dict[int, str],
    task:      str,
    save_path: str,
) -> pd.DataFrame:
    """Yanlış tahmin edilen örnekleri CSV olarak kaydeder."""
    mask = y_true != y_pred
    errors = test_df[mask].copy()
    errors["true_label"] = [label_inv[l] for l in y_true[mask]]
    errors["pred_label"] = [label_inv[l] for l in y_pred[mask]]

    if task == "component":
        cols = ["text", "true_label", "pred_label", "topic", "source_id"]
    else:
        cols = ["claim_text", "evidence_text", "true_label", "pred_label", "topic", "source_id"]

    errors[cols].to_csv(save_path, index=False, encoding="utf-8")
    logger.info(f"Hata analizi kaydedildi: {save_path} ({len(errors)} hata)")
    return errors


# ──────────────────────────────────────────────
# 5) HTML Karşılaştırma Raporu
# ──────────────────────────────────────────────
def generate_html_report(
    results:       Dict,  # {model_key: {component: metrics, relation: metrics}}
    output_path:   str = "results/comparison_report.html",
) -> None:
    """İki modelin sonuçlarını görsel bir HTML raporuna dönüştürür."""

    def metric_row(name, modernbert_val, roberta_val):
        mb = float(modernbert_val)
        rb = float(roberta_val)
        winner = "modernbert" if mb > rb else ("roberta" if rb > mb else "tie")
        mb_style = ' style="color:#16a34a;font-weight:bold;"' if winner == "modernbert" else ""
        rb_style = ' style="color:#16a34a;font-weight:bold;"' if winner == "roberta" else ""
        return f"""
        <tr>
          <td>{name}</td>
          <td{mb_style}>{mb:.4f}</td>
          <td{rb_style}>{rb:.4f}</td>
        </tr>"""

    sections = []
    for task in ["component", "relation"]:
        task_label = "Bileşen Sınıflandırma (Claim / Premise / Background / Other)" if task == "component" \
                     else "İlişki Tahmini (Evidence / Justify / Antithesis / Concession / Rebuttal / None)"

        mb_metrics = results.get("modernbert", {}).get(task, {})
        rb_metrics = results.get("roberta",    {}).get(task, {})

        if not mb_metrics and not rb_metrics:
            continue

        rows = []
        for key in ["macro_f1", "micro_f1", "accuracy"]:
            mb_val = mb_metrics.get(key, 0)
            rb_val = rb_metrics.get(key, 0)
            rows.append(metric_row(key.replace("_", " ").upper(), mb_val, rb_val))

        # Per-class F1
        for model_key, metrics in [("modernbert", mb_metrics), ("roberta", rb_metrics)]:
            cr = metrics.get("classification_report", {})
            for cls_name in cr:
                if cls_name in ("accuracy", "macro avg", "weighted avg"):
                    continue

        sections.append(f"""
        <section>
          <h2>📋 {task_label}</h2>
          <table>
            <thead>
              <tr><th>Metrik</th><th>ModernBERT-TR</th><th>Türkçe RoBERTa</th></tr>
            </thead>
            <tbody>{"".join(rows)}</tbody>
          </table>
        </section>
        """)

    # Confusion matrix görüntülerini ekle
    img_section = "<section><h2>🔍 Confusion Matrix'ler</h2><div class='img-grid'>"
    for model_key in MODEL_KEYS:
        for task in ["component", "relation"]:
            img_path = f"results/{model_key}_{task}_cm.png"
            if os.path.exists(img_path):
                rel_path = os.path.basename(img_path)
                label = f"{model_key.capitalize()} — {'Bileşen' if task == 'component' else 'İlişki'}"
                img_section += f'<figure><img src="{rel_path}" alt="{label}"><figcaption>{label}</figcaption></figure>'
    img_section += "</div></section>"

    from datetime import datetime
    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Türkçe Argüman Madenciliği — Model Karşılaştırması</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #e2e8f0; padding: 2rem; }}
    h1 {{ text-align: center; font-size: 2rem; margin-bottom: 0.5rem;
          background: linear-gradient(135deg, #6366f1, #a855f7); -webkit-background-clip: text;
          -webkit-text-fill-color: transparent; }}
    .subtitle {{ text-align: center; color: #94a3b8; margin-bottom: 2rem; }}
    section {{ background: #1e293b; border-radius: 12px; padding: 1.5rem; margin-bottom: 2rem;
               border: 1px solid #334155; }}
    h2 {{ font-size: 1.2rem; margin-bottom: 1rem; color: #a5b4fc; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ background: #334155; padding: 0.75rem 1rem; text-align: left; font-size: 0.85rem;
          text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8; }}
    td {{ padding: 0.7rem 1rem; border-bottom: 1px solid #334155; font-size: 0.95rem; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #253148; }}
    .img-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; }}
    figure {{ background: #253148; border-radius: 8px; padding: 1rem; text-align: center; }}
    figure img {{ width: 100%; border-radius: 6px; }}
    figcaption {{ margin-top: 0.5rem; color: #94a3b8; font-size: 0.85rem; }}
    footer {{ text-align: center; color: #475569; margin-top: 2rem; font-size: 0.8rem; }}
  </style>
</head>
<body>
  <h1>🇹🇷 Türkçe Argüman Madenciliği</h1>
  <p class="subtitle">ModernBERT-TR vs. Türkçe RoBERTa — Model Karşılaştırma Raporu</p>
  {"".join(sections)}
  {img_section}
  <footer>Rapor oluşturulma tarihi: {datetime.now().strftime("%d.%m.%Y %H:%M")} &nbsp;|&nbsp; TÜBİTAK 2209-A</footer>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"✅ HTML rapor oluşturuldu: {output_path}")


# ──────────────────────────────────────────────
# 6) Ana Değerlendirme Döngüsü
# ──────────────────────────────────────────────
def run_evaluation(
    tasks:     List[str] = ["component", "relation"],
    data_dir:  str = "data/processed",
    model_dir: str = "models",
    out_dir:   str = "results",
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    all_results = {}

    for model_key in MODEL_KEYS:
        all_results[model_key] = {}
        logger.info(f"\n{'='*50}\nModel: {model_key}\n{'='*50}")

        for task in tasks:
            task_model_dir = os.path.join(model_dir, model_key, task)
            if not os.path.exists(task_model_dir):
                logger.warning(f"Model bulunamadı: {task_model_dir} — atlanıyor.")
                continue

            # Test verisi
            test_path = os.path.join(data_dir, f"{task}_test.csv")
            if not os.path.exists(test_path):
                logger.warning(f"Test verisi bulunamadı: {test_path} — atlanıyor.")
                continue

            test_df = pd.read_csv(test_path)
            label_inv = COMPONENT_LABELS_INV if task == "component" else RELATION_LABELS_INV

            # Tahmin
            logger.info(f"Tahmin yapılıyor: {model_key} / {task}...")
            y_pred = predict_on_test(task_model_dir, test_df, task)
            y_true = test_df["label"].values

            # Metrikler
            metrics = compute_full_metrics(y_true, y_pred, label_inv)
            all_results[model_key][task] = metrics
            logger.info(f"Macro F1: {metrics['macro_f1']}")

            # Confusion matrix
            cm_path = os.path.join(out_dir, f"{model_key}_{task}_cm.png")
            title = f"{model_key.capitalize()} — {'Bileşen' if task == 'component' else 'İlişki'}"
            plot_confusion_matrix(y_true, y_pred, label_inv, title, cm_path)

            # Hata analizi
            err_path = os.path.join(out_dir, f"{model_key}_{task}_errors.csv")
            error_analysis(test_df, y_true, y_pred, label_inv, task, err_path)

            # JSON'a kaydet
            results_path = os.path.join(out_dir, f"{model_key}_{task}_eval.json")
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

    # HTML raporu
    generate_html_report(all_results)

    return all_results


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Değerlendirme ve Karşılaştırma")
    parser.add_argument("--task", type=str, default="all",
                        choices=["all", "component", "relation"],
                        help="Değerlendirilecek görev")
    parser.add_argument("--data-dir",  type=str, default="data/processed")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--out-dir",   type=str, default="results")
    args = parser.parse_args()

    tasks = ["component", "relation"] if args.task == "all" else [args.task]
    run_evaluation(tasks=tasks, data_dir=args.data_dir,
                   model_dir=args.model_dir, out_dir=args.out_dir)
    print("\n✅ Değerlendirme tamamlandı! 'results/comparison_report.html' dosyasını açın.")
