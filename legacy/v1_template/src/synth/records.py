"""
records.py — İskelet + LLM çıktısını projenin JSON kayıt biçimine dönüştürür.

Çıktı, `src/data_utils.py` tarafından okunan biçimle uyumludur (claim / Evidence / other /
support / attack) ve ek olarak şunları taşır:
  - edus      : metin sırasındaki tüm birimler (EDU segmentasyonu ve bağlam-farkında modeller için)
  - synthetic : köken bilgisi (arka uç, model, tohum, iskelet, uyarılar, doğrulama skoru,
                artırım türü, ebeveyn kayıt)
"""

import copy
from typing import Dict, List, Optional

from .skeleton import Skeleton, connective_sense
from .validate import assemble_paragraph, check_graph


def tr_capitalize(s: str) -> str:
    if not s:
        return s
    c = s[0]
    up = {"i": "İ", "ı": "I"}.get(c, c.upper())
    return up + s[1:]


def build_record(sk: Skeleton, out: Dict, rec_id: str, provenance: Dict) -> Dict:
    texts = {u["id"]: u["text"].strip() for u in out["units"]}
    edus: List[Dict] = []
    for i, su in enumerate(sk.units):
        edus.append({
            "id": su.id, "text": texts[su.id], "label": su.label, "order": i,
            "is_major": su.is_major, "evidence_type": su.evidence_type,
            "connective": su.connective, "connective_sense": connective_sense(su),
            "connective_mode": su.connective_mode, "joins_next": su.joins_next,
        })
    data = {
        "link": "",
        "type": sk.genre,
        "topic": sk.topic,
        "text": assemble_paragraph([e["text"] for e in edus]),
        "claim": [{"id": e["id"], "text": e["text"], "label": "claim"} for e in edus if e["label"] == "claim"],
        "Evidence": [{"id": e["id"], "text": e["text"], "label": "evidence"} for e in edus if e["label"] == "evidence"],
        "other": [{"id": e["id"], "text": e["text"], "label": "other"} for e in edus if e["label"] == "other"],
        "support": [{"from": s, "to": t} for s, t, r in sk.relations if r == "support"],
        "attack": [{"from": s, "to": t} for s, t, r in sk.relations if r == "attack"],
        "edus": edus,
        "synthetic": dict(provenance, skeleton=sk.to_dict()),
    }
    return {"id": rec_id, "data": data}


def record_labels_relations(rec: Dict):
    d = rec["data"]
    labels = {e["id"]: e["label"] for e in d["edus"]}
    rels = [(r["from"], r["to"], "support") for r in d["support"]] + \
           [(r["from"], r["to"], "attack") for r in d["attack"]]
    return labels, rels


def validate_record_graph(rec: Dict) -> List[str]:
    labels, rels = record_labels_relations(rec)
    return check_graph(labels, rels)


def replace_unit_text(rec: Dict, uid: str, new_text: str) -> None:
    d = rec["data"]
    for key in ("claim", "Evidence", "other", "edus"):
        for u in d[key]:
            if u["id"] == uid:
                u["text"] = new_text
    d["text"] = assemble_paragraph([e["text"] for e in sorted(d["edus"], key=lambda e: e["order"])])


def derive(rec: Dict, new_id: str, augmentation: str, extra: Optional[Dict] = None) -> Dict:
    new = copy.deepcopy(rec)
    new["id"] = new_id
    syn = new["data"]["synthetic"]
    syn["augmentation"] = augmentation
    syn["parent"] = rec["id"]
    if extra:
        syn.update(extra)
    return new
