"""
skeleton.py — Argüman grafı iskeleti örnekleyici.

Eski şablon üreticilerinin temel hatası her paragrafın aynı yapıda olmasıydı
(1 iddia + 4 kanıt, sabit sıra, sabit ilişkiler). Burada yapı metinden ÖNCE ve
olasılıksal olarak örneklenir; LLM yalnızca bu yapıyı doğal Türkçeyle gerçekleştirir.
Böylece etiketler yapıdan gelir (doğru olduğu bilinir) ve dağılım kontrol edilebilir.

Örneklenen boyutlar:
  - iddia sayısı (1–3), ana iddianın konumu (baş / orta / son)
  - kanıt sayısı (0–5) ve her kanıtın hedefi (bir iddia ya da hiçbiri → 'none' çifti)
  - iddia→iddia ilişkileri (İ→İ)
  - ilişki tipi (destek / çürütme)
  - bağlaç kipi: açık (sözcük), ek-bağlaç (birim içi cümle), örtük (bağlaçsız)
  - kanıt tipi (istatistik, uzman görüşü, analoji, ...)
  - 'Diğer' (arka plan) birimleri (0–2)
  - tür, üslup, yazar profili, konu, ana iddianın duruşu
"""

import random
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

from .lexicon import CONNECTIVES, sense_of
from .topics import EVIDENCE_TYPES, GENRES, PERSONAS, REGISTERS, all_topics


@dataclass
class Unit:
    id: str
    label: str                       # claim | evidence | other
    is_major: bool = False
    target: Optional[str] = None     # ilişki hedefi (her zaman bir iddia)
    relation: Optional[str] = None   # support | attack | None
    evidence_type: Optional[str] = None
    connective_mode: str = "none"    # explicit | suffix | implicit | none
    connective: Optional[str] = None
    joins_next: bool = False         # True → birim cümle sonu içermez, sonraki birimle aynı cümle
    length: str = "orta"             # kisa | orta | uzun


@dataclass
class Skeleton:
    sample_id: str
    seed: int
    topic: str
    stance: str                      # lehte | aleyhte (ana iddianın konuya göre yönü)
    genre: str
    register: str
    persona: str
    units: List[Unit] = field(default_factory=list)   # METİN SIRASINDA
    relations: List[Tuple[str, str, str]] = field(default_factory=list)  # (from, to, type)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["relations"] = [list(r) for r in self.relations]
        return d

    def unit(self, uid: str) -> Unit:
        return next(u for u in self.units if u.id == uid)


@dataclass
class SkeletonConfig:
    claim_count_weights: Dict[int, float] = field(default_factory=lambda: {1: 0.55, 2: 0.33, 3: 0.12})
    evidence_count_weights: Dict[int, float] = field(
        default_factory=lambda: {0: 0.04, 1: 0.14, 2: 0.26, 3: 0.26, 4: 0.18, 5: 0.12})
    other_count_weights: Dict[int, float] = field(default_factory=lambda: {0: 0.45, 1: 0.40, 2: 0.15})
    p_attack: float = 0.42                 # kanıt ilişkilerinde çürütme oranı
    p_evidence_unattached: float = 0.10    # hiçbir iddiaya bağlı olmayan kanıt (zor negatif)
    p_claim_relation: float = 0.70         # ek iddianın ana iddiaya bağlanma olasılığı
    p_explicit: float = 0.45               # açık sözcük bağlacı
    p_suffix: float = 0.15                 # ek-bağlaç (aynı cümlede, hedeften hemen önce)
    p_misleading_connective: float = 0.08  # ilişkiyle "ters" eğilimli bağlaç (kısayolu kırar)
    major_claim_position: Dict[str, float] = field(
        default_factory=lambda: {"bas": 0.50, "orta": 0.20, "son": 0.30})


def _wchoice(rng: random.Random, weights: Dict) -> object:
    keys = list(weights.keys())
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def _pick_connective(rng: random.Random, relation: str, mode: str, misleading: bool) -> Optional[str]:
    if mode not in ("explicit", "suffix"):
        return None
    form = "sozcuk" if mode == "explicit" else "ek"
    want = relation
    if misleading:
        # ör. destekleyen kanıtta "ancak" — Türkçede "ancak bu sayede..." gibi kullanımlar mümkündür
        want = "support" if relation == "attack" else "attack"
    pool = [c for spec in CONNECTIVES.values()
            if spec["relation_hint"] == want and spec["form"] == form for c in spec["items"]]
    return rng.choice(pool) if pool else None


def sample_skeleton(sample_id: str, seed: int, cfg: SkeletonConfig = None,
                    topics: List[str] = None) -> Skeleton:
    cfg = cfg or SkeletonConfig()
    rng = random.Random(seed)
    topics = topics or all_topics()

    sk = Skeleton(
        sample_id=sample_id, seed=seed,
        topic=rng.choice(topics),
        stance=rng.choice(["lehte", "aleyhte"]),
        genre=rng.choice(list(GENRES.keys())),
        register=rng.choice(REGISTERS),
        persona=rng.choice(PERSONAS),
    )

    n_claims = _wchoice(rng, cfg.claim_count_weights)
    n_ev = _wchoice(rng, cfg.evidence_count_weights)
    n_other = _wchoice(rng, cfg.other_count_weights)

    units: List[Unit] = []
    claims = [Unit(id=f"c{i+1}", label="claim", is_major=(i == 0),
                   length=rng.choice(["kisa", "orta", "orta", "uzun"])) for i in range(n_claims)]
    units.extend(claims)

    # İ→İ ilişkileri: ek iddialar ana iddiayı destekler/çürütür (alt-iddia / karşı-iddia)
    for c in claims[1:]:
        if rng.random() < cfg.p_claim_relation:
            c.target = "c1"
            c.relation = "attack" if rng.random() < cfg.p_attack else "support"
            c.connective_mode = "explicit" if rng.random() < cfg.p_explicit else "implicit"
            c.connective = _pick_connective(rng, c.relation, c.connective_mode, False)

    used_suffix_targets = set()
    for i in range(n_ev):
        e = Unit(id=f"e{i+1}", label="evidence",
                 evidence_type=rng.choice(list(EVIDENCE_TYPES.keys())),
                 length=rng.choice(["kisa", "orta", "uzun"]))
        if rng.random() >= cfg.p_evidence_unattached:
            # Ana iddia daha sık hedeflenir
            weights = [3.0] + [1.0] * (len(claims) - 1)
            e.target = rng.choices([c.id for c in claims], weights=weights, k=1)[0]
            e.relation = "attack" if rng.random() < cfg.p_attack else "support"
            r = rng.random()
            if r < cfg.p_suffix and e.target not in used_suffix_targets:
                e.connective_mode = "suffix"
                used_suffix_targets.add(e.target)
            elif r < cfg.p_suffix + cfg.p_explicit:
                e.connective_mode = "explicit"
            else:
                e.connective_mode = "implicit"
            misleading = (e.connective_mode == "explicit" and rng.random() < cfg.p_misleading_connective)
            e.connective = _pick_connective(rng, e.relation, e.connective_mode, misleading)
            if e.connective is None and e.connective_mode in ("explicit", "suffix"):
                e.connective_mode = "implicit"
        units.append(e)

    for i in range(n_other):
        units.append(Unit(id=f"o{i+1}", label="other", length=rng.choice(["kisa", "orta"])))

    # ── Sıralama ──
    order = [u for u in units if not u.is_major and u.connective_mode != "suffix"]
    rng.shuffle(order)
    major = claims[0]
    pos = _wchoice(rng, cfg.major_claim_position)
    if pos == "bas":
        idx = 0
    elif pos == "son":
        idx = len(order)
    else:
        idx = rng.randint(0, len(order)) if order else 0
    order.insert(idx, major)
    # 'Diğer' birimleri çoğunlukla başa (arka plan) — %60
    for o in [u for u in order if u.label == "other"]:
        if rng.random() < 0.6:
            order.remove(o)
            order.insert(0, o)
    # Ek-bağlaçlı birimler hedef iddianın hemen önüne, aynı cümlede
    for u in units:
        if u.connective_mode == "suffix":
            t_idx = order.index(next(x for x in order if x.id == u.target))
            u.joins_next = True
            order.insert(t_idx, u)

    sk.units = order
    sk.relations = [(u.id, u.target, u.relation) for u in order if u.target and u.relation]
    return sk


def describe_connective(u: Unit) -> str:
    if u.connective_mode == "explicit":
        return f'Bu birimi "{u.connective}" bağlacıyla (veya cümle içinde doğal biçimde onunla) kur.'
    if u.connective_mode == "suffix":
        return (f'Bu birim "{u.connective}" yapısıyla bitsin ve NOKTA ile bitmesin; '
                f'cümle bir sonraki birimle (hedef iddia) tamamlanacak. Sonuna virgül koy.')
    if u.connective_mode == "implicit":
        return "Bu birimde ilişkiyi belirten hiçbir bağlaç kullanma (örtük ilişki); ilişki yalnızca anlamdan çıkmalı."
    return ""


def connective_sense(u: Unit) -> Optional[str]:
    return sense_of(u.connective) if u.connective else None
