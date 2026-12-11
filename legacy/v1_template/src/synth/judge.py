"""
judge.py — Kör yeniden etiketleme ile tutarlılık doğrulaması (round-trip).

Üretilen paragraf, iskelet bilgisi GİZLENEREK (birim kimlikleri u1..un olarak yeniden adlandırılır)
ikinci bir LLM çağrısıyla etiketlenir. Üretici iskelete uymuşsa bağımsız etiketleyici aynı yapıyı
bulmalıdır. Uyum düşükse örnek belirsiz/hatalı kabul edilip elenir.

Not: Aynı modeli hem üretici hem yargıç olarak kullanmak kendi önyargısını onaylama riskini taşır;
mümkünse --judge-backend ile farklı bir model seçin.
"""

from typing import Dict, Tuple

from .llm import Backend, call_with_retry
from .prompts import build_judge_prompt


def _edge_f1(gold: set, pred: set) -> float:
    if not gold and not pred:
        return 1.0
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def judge_record(backend: Backend, rec: Dict, seed: int) -> Dict:
    d = rec["data"]
    edus = sorted(d["edus"], key=lambda e: e["order"])
    to_blind = {e["id"]: f"u{i+1}" for i, e in enumerate(edus)}
    units = [{"id_blind": to_blind[e["id"]], "text": e["text"]} for e in edus]
    gold_labels = {to_blind[e["id"]]: e["label"] for e in edus}
    gold_rels = {(to_blind[r["from"]], to_blind[r["to"]], "support") for r in d["support"]} | \
                {(to_blind[r["from"]], to_blind[r["to"]], "attack") for r in d["attack"]}

    prompt = build_judge_prompt(d["text"], units)
    gold_payload = {"labels": gold_labels,
                    "relations": [{"from": s, "to": t, "type": r} for s, t, r in sorted(gold_rels)]}
    out = call_with_retry(backend, prompt, {"task": "judge", "seed": seed, "gold": gold_payload})

    pred_labels = out.get("labels", {}) if isinstance(out, dict) else {}
    pred_rels = set()
    for r in (out.get("relations", []) if isinstance(out, dict) else []):
        if isinstance(r, dict) and r.get("type") in ("support", "attack"):
            pred_rels.add((r.get("from"), r.get("to"), r.get("type")))
    comp_acc = sum(pred_labels.get(k) == v for k, v in gold_labels.items()) / max(len(gold_labels), 1)
    link_f1 = _edge_f1({(s, t) for s, t, _ in gold_rels}, {(s, t) for s, t, _ in pred_rels})
    rel_f1 = _edge_f1(gold_rels, pred_rels)
    return {"component_acc": round(comp_acc, 3), "link_f1": round(link_f1, 3), "relation_f1": round(rel_f1, 3)}


def passes(scores: Dict, min_comp: float, min_rel: float) -> Tuple[bool, str]:
    if scores["component_acc"] < min_comp:
        return False, f"dogrulama: bileşen uyumu {scores['component_acc']} < {min_comp}"
    if scores["relation_f1"] < min_rel:
        return False, f"dogrulama: ilişki F1 {scores['relation_f1']} < {min_rel}"
    return True, ""
