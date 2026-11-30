"""
validate.py — Üretilen örneklerin kalite ve tutarlılık denetimi.

Üç katman:
  1. Yapısal   : JSON şeması, birim kimlikleri/sırası iskeletle birebir mi, metin uzunlukları
  2. Dilsel    : Türkçe mi, yasaklı şablon ifadesi / meta-sızıntı var mı, bağlaç talimatına uyuldu mu
  3. Sembolik  : Argüman grafı kısıtları (hedef daima iddia, kendine ilişki yok, döngü yok,
                 'Diğer' ilişkiye katılmaz). Bu fonksiyon gerçek veri ve model çıktıları için de
                 kullanılabilir (nöro-sembolik katmanın ilk parçası).

Ayrıca `ShortcutGuard`, çürütme/destek birimlerinin ilk kelimesi üzerinde küresel kota uygular:
eski veride çürütmelerin %80'i 5 kelimeyle başlıyordu; bu, modelin öğrendiği kısayoldu.
"""

import re
import threading
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Tuple

from .lexicon import BANNED_PHRASES, META_LEAK_PATTERNS, all_word_connectives
from .skeleton import Skeleton

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
MIN_CHARS, MAX_CHARS = 15, 420


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"[^\w\s%]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def first_word(s: str) -> str:
    n = norm(s)
    return n.split(" ")[0] if n else ""


# ──────────────────────────────────────────────
# 1–2. Yapısal + dilsel denetim
# ──────────────────────────────────────────────
def check_generation(sk: Skeleton, out: Dict, strict_connectives: bool = False) -> Tuple[List[str], List[str]]:
    """(hatalar, uyarılar) döndürür. Hata → örnek reddedilir."""
    errors, warnings = [], []
    units = out.get("units") if isinstance(out, dict) else None
    if not isinstance(units, list):
        return ["sema: 'units' listesi yok"], warnings
    want_ids = [u.id for u in sk.units]
    got_ids = [u.get("id") for u in units if isinstance(u, dict)]
    if got_ids != want_ids:
        return [f"sema: birim kimlikleri/sırası uyuşmuyor {got_ids} != {want_ids}"], warnings

    word_conns = all_word_connectives()
    for su, ou in zip(sk.units, units):
        t = ou.get("text")
        if not isinstance(t, str) or not t.strip():
            errors.append(f"{su.id}: boş metin")
            continue
        t = t.strip()
        if "\n" in t:
            errors.append(f"{su.id}: satır sonu içeriyor")
        if not (MIN_CHARS <= len(t) <= MAX_CHARS):
            errors.append(f"{su.id}: uzunluk {len(t)} sınır dışı")
        low = norm(t)
        for b in BANNED_PHRASES:
            if norm(b) in low:
                errors.append(f"{su.id}: yasaklı kalıp '{b}'")
        for m in META_LEAK_PATTERNS:
            if re.search(rf"(^|\W){re.escape(m)}(\W|$)", t.lower()):
                errors.append(f"{su.id}: meta-sızıntı '{m}'")
        # Bağlaç uyumu
        if su.connective_mode == "explicit" and su.connective:
            if norm(su.connective) not in low:
                (errors if strict_connectives else warnings).append(f"{su.id}: '{su.connective}' bağlacı yok")
        elif su.connective_mode == "implicit":
            fw2 = " ".join(low.split(" ")[:3])
            hit = next((c for c in word_conns if fw2.startswith(norm(c) + " ") or fw2 == norm(c)), None)
            if hit:
                (errors if strict_connectives else warnings).append(f"{su.id}: örtük olmalıydı, '{hit}' ile başlıyor")
        elif su.connective_mode == "suffix":
            if t.endswith((".", "!", "?")):
                warnings.append(f"{su.id}: ek-bağlaçlı birim cümle sonu ile bitiyor")

    para = assemble_paragraph([u["text"] for u in units])
    if not any(ch in TR_CHARS for ch in para):
        errors.append("dil: Türkçe karakter yok")
    return errors, warnings


def assemble_paragraph(texts: List[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(t.strip() for t in texts)).strip()


# ──────────────────────────────────────────────
# 3. Sembolik graf kısıtları
# ──────────────────────────────────────────────
def check_graph(labels: Dict[str, str], relations: List[Tuple[str, str, str]]) -> List[str]:
    """Argüman grafı kısıtları. labels: id→claim|evidence|other; relations: (from, to, type)."""
    errs = []
    adj: Dict[str, List[str]] = {}
    for s, t, r in relations:
        if r not in ("support", "attack"):
            errs.append(f"kisit: bilinmeyen ilişki tipi {r}")
        if s == t:
            errs.append(f"kisit: kendine ilişki {s}")
        if labels.get(t) != "claim":
            errs.append(f"kisit: hedef iddia değil {s}->{t}")
        if labels.get(s) not in ("claim", "evidence"):
            errs.append(f"kisit: kaynak claim/evidence değil {s}")
        adj.setdefault(s, []).append(t)
    # Döngü denetimi (DFS)
    color: Dict[str, int] = {}

    def dfs(v) -> bool:
        color[v] = 1
        for w in adj.get(v, []):
            if color.get(w) == 1 or (color.get(w) is None and dfs(w)):
                return True
        color[v] = 2
        return False

    if any(color.get(v) is None and dfs(v) for v in list(adj)):
        errs.append("kisit: döngü var")
    return errs


# ──────────────────────────────────────────────
# Kısayol koruması (küresel ilk-kelime kotası)
# ──────────────────────────────────────────────
class ShortcutGuard:
    """Her ilişki tipi için tek bir ilk kelimenin payını sınırlar.

    max_share: bir ilk kelimenin o ilişki tipindeki birimler içindeki azami payı.
    warmup   : kota bu sayıda birim birikene kadar uygulanmaz.
    Bağlaçla başlaması İSTENEN birimler (explicit) kotaya dahil edilmez; aksi halde
    bağlaç dağılımının kendisi cezalandırılırdı.
    """

    def __init__(self, max_share: float = 0.08, warmup: int = 60):
        self.max_share = max_share
        self.warmup = warmup
        self.counts: Dict[str, Counter] = {"support": Counter(), "attack": Counter(), "claim": Counter()}
        self._lock = threading.Lock()

    def _keys(self, sk: Skeleton, out: Dict):
        for su, ou in zip(sk.units, out["units"]):
            if su.connective_mode == "explicit":
                continue
            key = su.relation if su.label == "evidence" and su.relation else ("claim" if su.label == "claim" else None)
            if key:
                yield key, first_word(ou["text"])

    def admit(self, sk: Skeleton, out: Dict) -> Optional[str]:
        """Kabul edilirse None, aksi halde ret nedeni döndürür (kabul edilince sayaç güncellenir)."""
        with self._lock:
            keys = list(self._keys(sk, out))
            for key, fw in keys:
                c = self.counts[key]
                total = sum(c.values())
                if total >= self.warmup and (c[fw] + 1) / (total + 1) > self.max_share:
                    return f"kisayol: '{fw}' ilk kelimesi {key} için kotayı aşıyor"
            for key, fw in keys:
                self.counts[key][fw] += 1
            return None

    def report(self, top: int = 8) -> Dict:
        return {k: {"toplam": sum(c.values()), "en_sik": c.most_common(top)} for k, c in self.counts.items()}
