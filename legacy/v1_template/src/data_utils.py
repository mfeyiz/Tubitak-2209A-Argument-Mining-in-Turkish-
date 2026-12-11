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
COMPONENT_LABELS = {"claim": 0, "evidence": 1, "other": 2}
COMPONENT_LABELS_INV = {v: k for k, v in COMPONENT_LABELS.items()}

RELATION_LABELS = {"support": 0, "attack": 1, "none": 2}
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
    Her claim ve evidence'ı ayrı satır olarak bir DataFrame'e dönüştürür.
    Sütunlar: text, label (int), label_name (str), source_id, topic
    """
    rows = []
    for rec in records:
        d = rec["data"]
        topic = d.get("topic", "")
        source_id = rec["id"]

        # Claim'ler
        for c in d.get("claim", []):
            text = c["text"].strip()
            if text:
                rows.append({
                    "text": text,
                    "label": COMPONENT_LABELS["claim"],
                    "label_name": "claim",
                    "source_id": source_id,
                    "component_id": c["id"],
                    "topic": topic,
                })

        # Evidence'lar
        for e in d.get("Evidence", []):
            text = e["text"].strip()
            if text:
                rows.append({
                    "text": text,
                    "label": COMPONENT_LABELS["evidence"],
                    "label_name": "evidence",
                    "source_id": source_id,
                    "component_id": e["id"],
                    "topic": topic,
                })

        # Other
        for o in d.get("other", []):
            text = o["text"].strip()
            if text:
                rows.append({
                    "text": text,
                    "label": COMPONENT_LABELS["other"],
                    "label_name": "other",
                    "source_id": source_id,
                    "component_id": o["id"],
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
    Her (claim, evidence) çifti için bir satır oluşturur.
    - Gerçek support/attack çiftleri pozitif örnekler
    - İlişki olmayan çiftler 'none' olarak negatif örnek
    """
    rows = []
    for rec in records:
        d = rec["data"]
        source_id = rec["id"]
        topic = d.get("topic", "")

        # Claim ve Evidence metinlerini id → metin sözlüğüne al
        claim_map = {c["id"]: c["text"].strip() for c in d.get("claim", [])}
        evidence_map = {e["id"]: e["text"].strip() for e in d.get("Evidence", [])}

        # Support çiftleri
        support_pairs = set()
        for s in d.get("support", []):
            ev_id, cl_id = s["from"], s["to"]
            if ev_id in evidence_map and cl_id in claim_map:
                rows.append({
                    "claim_text":    claim_map[cl_id],
                    "evidence_text": evidence_map[ev_id],
                    "label":         RELATION_LABELS["support"],
                    "label_name":    "support",
                    "source_id":     source_id,
                    "topic":         topic,
                })
                support_pairs.add((ev_id, cl_id))

        # Attack çiftleri
        attack_pairs = set()
        for a in d.get("attack", []):
            ev_id, cl_id = a["from"], a["to"]
            if ev_id in evidence_map and cl_id in claim_map:
                rows.append({
                    "claim_text":    claim_map[cl_id],
                    "evidence_text": evidence_map[ev_id],
                    "label":         RELATION_LABELS["attack"],
                    "label_name":    "attack",
                    "source_id":     source_id,
                    "topic":         topic,
                })
                attack_pairs.add((ev_id, cl_id))

        # None çiftleri: ilişki olmayan (claim, evidence) kombinasyonları
        # Veri dengesini korumak için en fazla (support+attack) sayısı kadar none ekle
        labeled_pairs = support_pairs | attack_pairs
        none_count = 0
        max_none = max(len(support_pairs) + len(attack_pairs), 1)

        for ev_id, ev_text in evidence_map.items():
            for cl_id, cl_text in claim_map.items():
                if (ev_id, cl_id) not in labeled_pairs and none_count < max_none:
                    rows.append({
                        "claim_text":    cl_text,
                        "evidence_text": ev_text,
                        "label":         RELATION_LABELS["none"],
                        "label_name":    "none",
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
# 6) Sentetik Veri — YALNIZCA Eğitim Setine
# ──────────────────────────────────────────────
def _norm_text(s: str) -> str:
    import re
    s = str(s).replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%]", " ", s)).strip()


def load_synthetic(synthetic_dir: str) -> List[Dict]:
    """
    synthetic_dir altındaki tüm koşuların synthetic.json dosyalarını okur
    (src/synth/pipeline.py çıktısı). Klasör yoksa boş liste döner.
    """
    if not synthetic_dir or not os.path.isdir(synthetic_dir):
        return []
    files = sorted(glob.glob(os.path.join(synthetic_dir, "**", "synthetic.json"), recursive=True))
    records = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info(f"Sentetik yüklendi: {f} — {len(data)} kayıt")
        records.extend(data)
    return records


def inject_synthetic(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    text_cols: List[str],
) -> pd.DataFrame:
    """
    Sentetik satırları eğitim setine ekler. Doğrulama/test setindeki herhangi bir metinle
    (normalize edilmiş) birebir çakışan sentetik satırlar atılır → sızıntı olmaz.
    """
    if syn_df is None or len(syn_df) == 0:
        return train_df
    held_out = set()
    for df in (val_df, test_df):
        for c in text_cols:
            held_out.update(_norm_text(t) for t in df[c].tolist())
    mask = np.ones(len(syn_df), dtype=bool)
    for c in text_cols:
        mask &= ~syn_df[c].map(_norm_text).isin(held_out).to_numpy()
    dropped = int((~mask).sum())
    if dropped:
        logger.info(f"Sızıntı önleme: val/test ile çakışan {dropped} sentetik satır atıldı")
    syn_df = syn_df[mask].copy()
    syn_df["is_synthetic"] = True
    syn_df["source_id"] = syn_df["source_id"].astype(str)
    train_df = train_df.copy()
    train_df["is_synthetic"] = False
    out = pd.concat([train_df, syn_df], ignore_index=True)
    logger.info(f"Eğitim seti: {len(train_df)} gerçek + {len(syn_df)} sentetik = {len(out)}")
    return out


# ──────────────────────────────────────────────
# 7) Ana Fonksiyon — Tek Çağrıyla Her Şeyi Hazırla
# ──────────────────────────────────────────────
def prepare_all(
    raw_dir: str = "data/raw",
    out_dir: str = "data/processed",
    synthetic_dir: str = None,
) -> Dict:
    """
    Tüm veri hazırlama adımlarını sırayla çalıştırır.
    synthetic_dir verilirse sentetik kayıtlar YALNIZCA eğitim setine eklenir
    (val/test daima gerçek veridir).
    Döndürür: {"component": (train, val, test), "relation": (train, val, test)}
    """
    records = load_all_json(raw_dir)
    syn_records = load_synthetic(synthetic_dir) if synthetic_dir else []

    # Component (Claim / Evidence / Other)
    comp_df = build_component_dataset(records)
    comp_train, comp_val, comp_test = split_dataset(comp_df)
    if syn_records:
        comp_train = inject_synthetic(comp_train, comp_val, comp_test,
                                      build_component_dataset(syn_records), ["text"])
    save_splits(comp_train, comp_val, comp_test, "component", out_dir)

    # Relation (Support / Attack / None)
    rel_df = build_relation_dataset(records)
    rel_train, rel_val, rel_test = split_dataset(rel_df)
    if syn_records:
        rel_train = inject_synthetic(rel_train, rel_val, rel_test,
                                     build_relation_dataset(syn_records), ["claim_text", "evidence_text"])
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
    syn_dir = sys.argv[3] if len(sys.argv) > 3 else None
    prepare_all(raw_dir, out_dir, syn_dir)
    print("\n✅ Veri hazırlama tamamlandı! 'data/processed/' klasörünü kontrol edin.")
