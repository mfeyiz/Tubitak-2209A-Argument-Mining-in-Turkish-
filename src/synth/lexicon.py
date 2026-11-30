"""
lexicon.py — Türkçe söylem bağlaçları sözlüğü ve yasaklı kalıplar.

Bağlaçlar Türkçe Söylem Bankası (TDB 1.2) / PDTB 3.0 anlam sınıflarına göre gruplanmıştır.
Bu sözlük hem sentetik üretimde (iskeletteki bağlaç ipucu) hem de ileride nöro-sembolik
katmanda (bağlaç → ilişki öncülü) ortak kaynak olarak kullanılır.

Not: "relation_hint" yalnızca bir eğilimdir; aynı bağlaç bağlama göre farklı ilişki
taşıyabilir. Üretimde bilinçli olarak "yanıltıcı" ve "örtük" örnekler de üretilir.
"""

from typing import Dict, List

# Anlam sınıfı → bağlaçlar. "form": sozcuk (cümle başı) | ek (cümle içi, birim sonu)
CONNECTIVES: Dict[str, Dict] = {
    "Comparison.Contrast": {
        "relation_hint": "attack",
        "form": "sozcuk",
        "items": ["ancak", "fakat", "ama", "oysa", "halbuki", "öte yandan", "buna karşın", "aksine"],
    },
    "Comparison.Concession": {
        "relation_hint": "attack",
        "form": "sozcuk",
        "items": ["buna rağmen", "yine de", "gene de", "her şeye rağmen", "ne var ki"],
    },
    "Comparison.Concession.Suffix": {
        "relation_hint": "attack",
        "form": "ek",
        # Birim bu yapıyla biter, cümle bir sonraki birimle tamamlanır.
        "items": ["-mesine rağmen", "-se de", "-diği halde", "her ne kadar ... -se de"],
    },
    "Contingency.Cause": {
        "relation_hint": "support",
        "form": "sozcuk",
        "items": ["çünkü", "zira", "nitekim", "bu nedenle", "bu yüzden", "dolayısıyla", "bundan dolayı"],
    },
    "Contingency.Cause.Suffix": {
        "relation_hint": "support",
        "form": "ek",
        "items": ["-diği için", "-dığından", "-mesi nedeniyle", "-den dolayı"],
    },
    "Expansion.Conjunction": {
        "relation_hint": "support",
        "form": "sozcuk",
        "items": ["ayrıca", "üstelik", "bunun yanı sıra", "hatta", "bununla birlikte", "dahası"],
    },
    "Expansion.Instantiation": {
        "relation_hint": "support",
        "form": "sozcuk",
        "items": ["örneğin", "mesela", "nitekim", "söz gelimi"],
    },
    "Expansion.Specification": {
        "relation_hint": "support",
        "form": "sozcuk",
        "items": ["özellikle", "başka bir deyişle", "yani", "kısacası"],
    },
}


def connectives_for(relation: str, form: str = None) -> List[str]:
    """İlişki tipine (support/attack) uygun bağlaçları döndürür."""
    out = []
    for sense, spec in CONNECTIVES.items():
        if spec["relation_hint"] == relation and (form is None or spec["form"] == form):
            out.extend(spec["items"])
    return out


def all_word_connectives() -> List[str]:
    """Cümle başında görülebilecek sözcük bağlaçlarının tamamı (uzundan kısaya)."""
    items = {c for spec in CONNECTIVES.values() if spec["form"] == "sozcuk" for c in spec["items"]}
    return sorted(items, key=len, reverse=True)


def sense_of(connective: str) -> str:
    for sense, spec in CONNECTIVES.items():
        if connective in spec["items"]:
            return sense
    return "Unknown"


# ── Yasaklı kalıplar ───────────────────────────────────────────────
# Eski şablon üreticilerinden (generate_300.py, generate_rst_2000.py) ve
# 100 örneklik setten gelen kısayol ifadeleri. Model bu kalıpları ezberlediği için
# yeni sentetik veride kesinlikle bulunmamalı.
BANNED_PHRASES: List[str] = [
    "karşı argüman olarak",
    "buna itiraz edenler",
    "buna karşı çıkanlar",
    "muhalif görüş",
    "eleştiriler, uygulamanın",
    "savunanlar, bunun",
    "destekleyenler, bunun",
    "uygulama doğru planlandığında",
    "benzer uygulamaların yapıldığı yerlerde",
    "pilot denemelerde sistemin",
    "uzun vadede daha öngörülebilir bir düzen",
    "genel olarak doğru bir adımdır",
    "sürdürülmesi çoğu durumda mantıklıdır",
    "mevcut duruma göre daha avantajlı görünüyor",
    "doğru tasarlanırsa toplum için yararlı olabilir",
    "daha güçlü bir uygulamaya geçilmesi faydalı olur",
    "uzun vadede beklenen bir çözümdür",
    "bu tartışma son aylarda",
    "tartışma yalnızca teknik değil",
    "toplumsal farkındalık arttıkça",
    "akademik araştırmaların ve kamu politikalarının merkezine",
    "kesinlikle önceliklendirilmelidir",
    "vazgeçilmez bir zorunluluk hâline gelmiştir",
    "%40 oranında maliyet avantajı",
    "felaket senaryoları çizen",
]

# Üretilen metinlerde istenmeyen meta-ifadeler (LLM'in görevi açıklaması vb.)
META_LEAK_PATTERNS: List[str] = [
    "iddia:", "kanıt:", "claim", "evidence", "bu paragrafta", "argüman birimi",
    "c1", "e1", "e2", "o1",
]
