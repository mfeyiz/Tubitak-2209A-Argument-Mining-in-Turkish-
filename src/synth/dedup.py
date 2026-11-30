"""
dedup.py — Karakter n-gram (shingle) tabanlı yakın-kopya filtresi (yalnız standart kütüphane).

Eski veride 550 cümlenin yalnızca 132'si benzersizdi ve test cümlelerinin %97'si eğitimde
birebir geçiyordu. Bu indeks:
  - gerçek veri setindeki (data/raw) tüm birimlere,
  - daha önce üretilmiş sentetik birimlere
karşı Jaccard benzerliği yüksek birimleri reddeder.

Ölçek: Ters indeks + aday ön-eleme; birkaç on bin birim için yeterince hızlıdır.
"""

import glob
import json
import os
import threading
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .validate import norm


def shingles(text: str, n: int = 5) -> Set[str]:
    s = f" {norm(text)} "
    if len(s) <= n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class NearDupIndex:
    def __init__(self, threshold: float = 0.75, n: int = 5, max_postings: int = 2000):
        self.threshold = threshold
        self.n = n
        self.max_postings = max_postings
        self.docs: List[Set[str]] = []
        self.meta: List[str] = []
        self.inv: Dict[str, List[int]] = defaultdict(list)
        self._lock = threading.Lock()

    def _query(self, sh: Set[str]) -> Tuple[float, Optional[str]]:
        cand: Dict[int, int] = defaultdict(int)
        for g in sh:
            post = self.inv.get(g)
            if post and len(post) < self.max_postings:  # çok sık n-gramlar ayırt edici değil
                for d in post:
                    cand[d] += 1
        best, best_src = 0.0, None
        need = self.threshold * len(sh) / (1 + self.threshold)  # Jaccard ≥ t için gereken asgari kesişim
        for d, inter in cand.items():
            if inter < need:
                continue
            j = inter / (len(sh) + len(self.docs[d]) - inter)
            if j > best:
                best, best_src = j, self.meta[d]
        return best, best_src

    def check(self, text: str) -> Tuple[float, Optional[str]]:
        with self._lock:
            return self._query(shingles(text, self.n))

    def add(self, text: str, source: str):
        sh = shingles(text, self.n)
        with self._lock:
            idx = len(self.docs)
            self.docs.append(sh)
            self.meta.append(source)
            for g in sh:
                self.inv[g].append(idx)

    def check_many(self, texts: Iterable[str]) -> List[Tuple[float, Optional[str]]]:
        return [self.check(t) for t in texts]

    def __len__(self):
        return len(self.docs)


def unit_texts_from_record(rec: Dict) -> List[str]:
    d = rec.get("data", rec)
    out = []
    for key in ("claim", "Evidence", "other"):
        for u in d.get(key, []) or []:
            if isinstance(u, dict) and u.get("text"):
                out.append(u["text"])
    return out


def seed_index_from_dirs(index: NearDupIndex, dirs: List[str]) -> int:
    """Verilen klasörlerdeki tüm .json/.jsonl kayıtlarının birimlerini indekse ekler."""
    added = 0
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for path in sorted(glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "*.jsonl"))):
            if os.path.basename(path) in ("manifest.json", "stats.json"):
                continue
            with open(path, "r", encoding="utf-8") as f:
                if path.endswith(".jsonl"):
                    recs = [json.loads(ln) for ln in f if ln.strip()]
                else:
                    data = json.load(f)
                    recs = data if isinstance(data, list) else []
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                for t in unit_texts_from_record(rec):
                    index.add(t, f"{os.path.basename(path)}:{rec.get('id')}")
                    added += 1
    return added
