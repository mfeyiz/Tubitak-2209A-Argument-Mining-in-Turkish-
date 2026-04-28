"""
data_utils.py — Türkçe Argüman Madenciliği Veri Hazırlama Modülü
=================================================================
Bu modül JSON veri setinizi iki farklı görev için hazırlar:

  Görev 1 — Component Classification (Bileşen Sınıflandırma):
    Her cümle/EDU için: claim / evidence / other

  Görev 2 — Relation Classification (İlişki Tahmini):
    Her (claim, evidence) çifti için: support / attack / none

Yeni veri eklemek için:
  - Aynı JSON formatında yeni dosyayı data/raw/ klasörüne koyun.
  - Bu script otomatik olarak tüm .json dosyalarını birleştirir.
"""

import json
import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Sabitler
# ──────────────────────────────────────────────
COMPONENT_LABELS = {"Claim": 0, "Premise": 1, "Background": 2, "Other": 3}
COMPONENT_LABELS_INV = {v: k for k, v in COMPONENT_LABELS.items()}

RELATION_LABELS = {"Evidence": 0, "Justify": 1, "Antithesis": 2, "Concession": 3, "Rebuttal": 4, "None": 5}
RELATION_LABELS_INV = {v: k for k, v in RELATION_LABELS.items()}

# Train / Validation / Test oranları
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42


# ──────────────────────────────────────────────
# 1) JSON Yükleme
# ──────────────────────────────────────────────
def load_all_json(raw_dir: str = "data/raw") -> List[Dict]:
    """
    data/raw/ altındaki tüm .json dosyalarını okur ve birleştirir.
    Yeni veri eklemek için yeni bir .json dosyasını bu klasöre koyun.
    """
    pattern = os.path.join(raw_dir, "*.json")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"'{raw_dir}' klasöründe hiç .json dosyası bulunamadı!")

    all_records = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info(f"Yüklendi: {f} — {len(data)} kayıt")
        all_records.extend(data)

    logger.info(f"Toplam kayıt sayısı: {len(all_records)}")
    return all_records


# ──────────────────────────────────────────────
# 2) Görev 1 — Component Veri Seti
# ──────────────────────────────────────────────
def build_component_dataset(records: List[Dict]) -> pd.DataFrame:
    """
    Her bileşeni ayrı satır olarak bir DataFrame'e dönüştürür.
    Sütunlar: text, label (int), label_name (str), source_id, topic
    """
    rows = []
    for rec in records:
        d = rec["data"]
        topic = d.get("topic", "")
        source_id = rec["id"]

        for c in d.get("components", []):
            text = c["text"].strip()
            label_name = c.get("label", "Other")
            if label_name not in COMPONENT_LABELS:
                label_name = "Other"
                
            if text:
                rows.append({
                    "text": text,
                    "label": COMPONENT_LABELS[label_name],
                    "label_name": label_name,
                    "source_id": source_id,
                    "component_id": c["id"],
                    "topic": topic,
                })

    df = pd.DataFrame(rows)
    logger.info(f"Component veri seti: {len(df)} satır")
    logger.info(f"Etiket dağılımı:\n{df['label_name'].value_counts().to_string()}")
    return df


# ──────────────────────────────────────────────
# 3) Görev 2 — Relation Veri Seti
# ──────────────────────────────────────────────
def build_relation_dataset(records: List[Dict]) -> pd.DataFrame:
    """
    Her (kaynak, hedef) bileşen çifti için RST ilişkilerini çıkarır.
    İlişki olmayan çiftler 'None' olarak negatif örnek olarak eklenir.
    """
    rows = []
    for rec in records:
        d = rec["data"]
        source_id = rec["id"]
        topic = d.get("topic", "")

        # ID -> Metin haritası
        comp_map = {c["id"]: c["text"].strip() for c in d.get("components", [])}
        
        labeled_pairs = set()
        
        # Gerçek ilişkiler (RST)
        relations = d.get("relations", [])
        for rel in relations:
            from_id, to_id, rel_type = rel.get("from"), rel.get("to"), rel.get("type", "None")
            if from_id in comp_map and to_id in comp_map and rel_type in RELATION_LABELS:
                rows.append({
                    "claim_text":    comp_map[to_id],  # Hedef
                    "evidence_text": comp_map[from_id], # Kaynak (Öncül vs)
                    "label":         RELATION_LABELS[rel_type],
                    "label_name":    rel_type,
                    "source_id":     source_id,
                    "topic":         topic,
                })
                labeled_pairs.add((from_id, to_id))

        # None çiftleri: rastgele bileşen çiftleri
        none_count = 0
        max_none = max(len(relations), 1)

        comp_ids = list(comp_map.keys())
        for from_id in comp_ids:
            for to_id in comp_ids:
                if from_id != to_id and (from_id, to_id) not in labeled_pairs and none_count < max_none:
                    rows.append({
                        "claim_text":    comp_map[to_id],
                        "evidence_text": comp_map[from_id],
                        "label":         RELATION_LABELS["None"],
                        "label_name":    "None",
                        "source_id":     source_id,
                        "topic":         topic,
                    })
                    none_count += 1

    df = pd.DataFrame(rows)
    logger.info(f"Relation veri seti: {len(df)} satır")
    logger.info(f"Etiket dağılımı:\n{df['label_name'].value_counts().to_string()}")
    return df


# ──────────────────────────────────────────────
# 4) Train / Validation / Test Bölme
# ──────────────────────────────────────────────
def split_dataset(
    df: pd.DataFrame,
    stratify_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    DataFrame'i stratified biçimde train/val/test olarak böler.
    source_id bazlı sızdırmazlık (data leakage önleme) uygulanır:
    aynı paragraftan gelen örnekler aynı split'e gider.
    """
    # Unique source_id'leri böl (paragraf bazlı bölme)
    unique_sources = df["source_id"].unique()
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(unique_sources)

    n = len(unique_sources)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_ids = unique_sources[:n_train]
    val_ids   = unique_sources[n_train:n_train + n_val]
    test_ids  = unique_sources[n_train + n_val:]

    train_df = df[df["source_id"].isin(train_ids)].reset_index(drop=True)
    val_df   = df[df["source_id"].isin(val_ids)].reset_index(drop=True)
    test_df  = df[df["source_id"].isin(test_ids)].reset_index(drop=True)

    logger.info(f"Split — Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return train_df, val_df, test_df


# ──────────────────────────────────────────────
# 5) Kaydetme
# ──────────────────────────────────────────────
def save_splits(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    task:     str,  # "component" veya "relation"
    out_dir:  str = "data/processed",
) -> None:
    """İşlenmiş split'leri CSV olarak kaydeder."""
    os.makedirs(out_dir, exist_ok=True)
    train_df.to_csv(os.path.join(out_dir, f"{task}_train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(  os.path.join(out_dir, f"{task}_val.csv"),   index=False, encoding="utf-8")
    test_df.to_csv( os.path.join(out_dir, f"{task}_test.csv"),  index=False, encoding="utf-8")
    logger.info(f"'{task}' veri seti '{out_dir}/' klasörüne kaydedildi.")


# ──────────────────────────────────────────────
# 6) Ana Fonksiyon — Tek Çağrıyla Her Şeyi Hazırla
# ──────────────────────────────────────────────
def prepare_all(raw_dir: str = "data/raw", out_dir: str = "data/processed") -> Dict:
    """
    Tüm veri hazırlama adımlarını sırayla çalıştırır.
    Döndürür: {"component": (train, val, test), "relation": (train, val, test)}
    """
    records = load_all_json(raw_dir)

    # Component (Claim / Evidence / Other)
    comp_df = build_component_dataset(records)
    comp_train, comp_val, comp_test = split_dataset(comp_df)
    save_splits(comp_train, comp_val, comp_test, "component", out_dir)

    # Relation (Support / Attack / None)
    rel_df = build_relation_dataset(records)
    rel_train, rel_val, rel_test = split_dataset(rel_df)
    save_splits(rel_train, rel_val, rel_test, "relation", out_dir)

    return {
        "component": (comp_train, comp_val, comp_test),
        "relation":  (rel_train, rel_val, rel_test),
    }


# ──────────────────────────────────────────────
# Doğrudan çalıştırma
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/processed"
    prepare_all(raw_dir, out_dir)
    print("\n✅ Veri hazırlama tamamlandı! 'data/processed/' klasörünü kontrol edin.")
