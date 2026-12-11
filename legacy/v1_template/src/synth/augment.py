"""
augment.py — Kısayol kırıcı veri artırımı.

1. connective_dropout : Açık bağlaçla başlayan birimlerden bağlacı siler ("Ancak maliyet..." →
   "Maliyet..."). Model, ilişkiyi yalnızca bağlaçtan değil anlamdan öğrenmeye zorlanır.
   LLM çağrısı gerektirmez.
2. counterfactual     : Bir kanıtı, ilişkisinin yönü tersine dönecek şekilde EN AZ değişiklikle
   LLM'e yeniden yazdırır (destek ↔ çürütme). Ortaya çıkan minimal çift, modelin yüzeysel
   ipuçları yerine anlamsal farkı öğrenmesini sağlar (karşı-olgusal veri artırımı).

Her iki türev de ebeveyn kaydı ile aynı veri bölmesine (yalnız eğitim) girer.
"""

import difflib
import random
import re
from typing import Dict, Optional, Tuple

from .lexicon import BANNED_PHRASES, all_word_connectives
from .llm import Backend, call_with_retry
from .prompts import build_counterfactual_prompt
from .records import derive, replace_unit_text, tr_capitalize
from .validate import norm


def _strip_leading_connective(text: str, connective: str) -> Optional[str]:
    pattern = re.compile(r"^\s*" + re.escape(connective) + r"\s*[,;:]?\s+", re.IGNORECASE)
    m = pattern.match(text)
    if not m:
        # Türkçe büyük İ/ı için normalize ederek bir kez daha dene
        if not norm(text).startswith(norm(connective) + " "):
            return None
        n_words = len(connective.split())
        rest = text.split(None, n_words)
        if len(rest) <= n_words:
            return None
        stripped = rest[n_words].lstrip(",;: ")
    else:
        stripped = text[m.end():]
    stripped = stripped.strip()
    if len(stripped) < 12:
        return None
    return tr_capitalize(stripped)


def connective_dropout(rec: Dict, new_id: str) -> Optional[Dict]:
    changes = []
    conns = all_word_connectives()
    new = derive(rec, new_id, "connective_dropout")
    for e in new["data"]["edus"]:
        if e["connective_mode"] != "explicit":
            continue
        cand = [e["connective"]] + [c for c in conns if c != e["connective"]]
        for c in cand:
            if not c:
                continue
            s = _strip_leading_connective(e["text"], c)
            if s:
                replace_unit_text(new, e["id"], s)
                e["connective_mode"] = "dropped"
                changes.append(e["id"])
                break
    if not changes:
        return None
    new["data"]["synthetic"]["dropped_units"] = changes
    return new


def counterfactual(backend: Backend, rec: Dict, new_id: str, seed: int,
                   min_ratio: float = 0.35, max_ratio: float = 0.97) -> Tuple[Optional[Dict], str]:
    """(yeni_kayıt | None, ret_nedeni)."""
    rng = random.Random(seed)
    d = rec["data"]
    rels = [(r["from"], r["to"], "support") for r in d["support"]] + \
           [(r["from"], r["to"], "attack") for r in d["attack"]]
    ev_ids = {e["id"] for e in d["Evidence"]}
    rels = [r for r in rels if r[0] in ev_ids]
    if not rels:
        return None, "cf: ilişkili kanıt yok"
    src, tgt, old = rng.choice(rels)
    text_of = {e["id"]: e["text"] for e in d["edus"]}
    prompt = build_counterfactual_prompt(d["text"], text_of[tgt], text_of[src], old)
    out = call_with_retry(backend, prompt, {"task": "counterfactual", "seed": seed,
                                            "evidence_text": text_of[src]})
    new_text = (out.get("text") or "").strip() if isinstance(out, dict) else ""
    if not new_text:
        return None, "cf: boş çıktı"
    ratio = difflib.SequenceMatcher(None, norm(text_of[src]), norm(new_text)).ratio()
    if not (min_ratio <= ratio <= max_ratio):
        return None, f"cf: benzerlik oranı {ratio:.2f} aralık dışı"
    if any(norm(b) in norm(new_text) for b in BANNED_PHRASES):
        return None, "cf: yasaklı kalıp"

    new_rel = "attack" if old == "support" else "support"
    new = derive(rec, new_id, "counterfactual",
                 {"flipped": {"from": src, "to": tgt, "old": old, "new": new_rel, "similarity": round(ratio, 3)}})
    nd = new["data"]
    replace_unit_text(new, src, new_text)
    nd["support"] = [r for r in nd["support"] if not (r["from"] == src and r["to"] == tgt)]
    nd["attack"] = [r for r in nd["attack"] if not (r["from"] == src and r["to"] == tgt)]
    nd[new_rel].append({"from": src, "to": tgt})
    for e in nd["edus"]:
        if e["id"] == src:
            e["connective"], e["connective_sense"], e["connective_mode"] = None, None, "rewritten"
    return new, ""
