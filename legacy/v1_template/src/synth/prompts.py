"""
prompts.py — Üretim, doğrulama (kör yeniden etiketleme) ve karşı-olgusal istemleri.

İstemler Türkçedir; çıktı her zaman tek bir JSON nesnesidir.
"""

import json
from typing import Dict, List

from .lexicon import BANNED_PHRASES
from .skeleton import Skeleton, describe_connective
from .topics import EVIDENCE_TYPES, GENRES

LENGTH_HINT = {"kisa": "8–14 kelime", "orta": "14–24 kelime", "uzun": "24–38 kelime"}

GEN_SYSTEM = """Sen Türkçe argümantatif metin yazarısın ve bir argüman madenciliği veri seti için \
etiketli paragraflar üretiyorsun. Sana bir argüman yapısı (iskelet) verilecek. Görevin bu yapıyı \
birebir gerçekleştiren, doğal, akıcı ve gerçek bir yayında görülebilecek bir Türkçe paragraf yazmak.

Kurallar:
1. Her birim için ayrı bir metin parçası yaz; parçalar verilen SIRAYLA birleştirildiğinde tek ve \
tutarlı bir paragraf oluşmalı.
2. Etiketlere sadık kal: İDDİA tartışmaya açık bir yargıdır; KANIT, hedef iddiayı belirtilen yönde \
(destek = kabul edilebilirliğini artırır, çürütme = azaltır) etkileyen gerekçe/veridir; DİĞER arka plan \
bilgisidir ve hiçbir iddiayı desteklemez ya da çürütmez.
3. Hedefi olmayan kanıt, paragraftaki hiçbir iddiayla ilişkili olmamalı (konuyla ilgili ama tarafsız bir \
bilgi gibi dursun).
4. Bağlaç talimatlarına uy. "Örtük" denen birimlerde ilişkiyi ele veren bağlaç kullanma.
5. Basmakalıp ve şablon ifadelerden kaçın; her paragraf kendine özgü kelime seçimine sahip olsun. \
Birimlere "Savunanlar", "Eleştirenler", "Karşı argüman olarak" gibi etiketi ele veren kalıplarla başlama.
6. Gerçek kişi adı ve doğrulanamaz gerçek kurum istatistiği uydurma; "bir araştırma", "belediye verileri", \
"sektör temsilcileri" gibi genel ifadeler kullan.
7. Metin parçalarında etiket adı, birim kimliği (c1, e2) veya açıklama yazma.
8. YALNIZCA geçerli bir JSON nesnesi döndür, başka hiçbir şey yazma."""


def _unit_line(sk: Skeleton, i: int) -> str:
    u = sk.units[i]
    parts = [f"{i+1}. [{u.id}] "]
    if u.label == "claim":
        parts.append("İDDİA" + (" (ANA İDDİA)" if u.is_major else ""))
        if u.is_major:
            parts.append(f" — konu hakkında {'LEHTE' if sk.stance == 'lehte' else 'ALEYHTE'} bir yargı")
    elif u.label == "evidence":
        parts.append(f"KANIT (tip: {u.evidence_type} — {EVIDENCE_TYPES[u.evidence_type]})")
    else:
        parts.append("DİĞER (arka plan; argümantatif değil)")
    if u.target:
        rel = "DESTEKLER" if u.relation == "support" else "ÇÜRÜTÜR"
        parts.append(f" → [{u.target}] iddiasını {rel}")
    elif u.label == "evidence":
        parts.append(" → hiçbir iddiayla ilişkili DEĞİL")
    parts.append(f" · uzunluk: {LENGTH_HINT[u.length]}")
    hint = describe_connective(u)
    if hint:
        parts.append(f" · {hint}")
    if i > 0 and sk.units[i - 1].joins_next:
        parts.append(" · Bu birim bir önceki birimle AYNI CÜMLENİN devamıdır: küçük harfle başla "
                     "(özel isim değilse) ve cümleyi sen bitir.")
    return "".join(parts)


def build_generation_prompt(sk: Skeleton) -> Dict[str, str]:
    lines = [_unit_line(sk, i) for i in range(len(sk.units))]
    ids = [u.id for u in sk.units]
    schema = {"units": [{"id": uid, "text": "..."} for uid in ids]}
    banned = "; ".join(f'"{b}"' for b in BANNED_PHRASES[:12])
    user = f"""Konu: {sk.topic}
Metin türü: {GENRES[sk.genre]}
Üslup: {sk.register}
Yazarın profili: {sk.persona}

Birimler (paragraftaki SIRAYLA):
{chr(10).join(lines)}

Şu ifadeleri KULLANMA: {banned}

Çıktı biçimi (birim sırası ve kimlikleri aynen korunmalı):
{json.dumps(schema, ensure_ascii=False)}"""
    return {"system": GEN_SYSTEM, "user": user}


JUDGE_SYSTEM = """Sen deneyimli bir argüman madenciliği etiketleyicisisin. Sana bir Türkçe paragraf ve \
paragrafın birimlere ayrılmış hali verilecek. Her birimi İDDİA (claim), KANIT (evidence) veya DİĞER (other) \
olarak etiketle; ardından kanıt→iddia ve iddia→iddia ilişkilerini destek (support) veya çürütme (attack) \
olarak belirt. İlişkisi olmayan birimler için ilişki yazma. Bir ilişkinin hedefi daima bir iddiadır. \
YALNIZCA geçerli bir JSON nesnesi döndür."""


def build_judge_prompt(paragraph: str, units: List[Dict]) -> Dict[str, str]:
    listing = "\n".join(f"[{u['id_blind']}] {u['text']}" for u in units)
    schema = {
        "labels": {"u1": "claim|evidence|other"},
        "relations": [{"from": "u2", "to": "u1", "type": "support|attack"}],
    }
    user = f"""Paragraf:
{paragraph}

Birimler:
{listing}

Çıktı biçimi:
{json.dumps(schema, ensure_ascii=False)}"""
    return {"system": JUDGE_SYSTEM, "user": user}


CF_SYSTEM = """Sen Türkçe metin editörüsün. Sana bir paragraf, paragraftaki bir hedef iddia ve o iddiayla \
ilişkili bir kanıt cümlesi verilecek. Kanıtı, iddiayla ilişkisinin YÖNÜ tersine dönecek şekilde (destek → \
çürütme ya da çürütme → destek) EN AZ değişiklikle yeniden yaz. Konu, uzunluk, üslup ve kanıt tipi aynı \
kalsın. Sadece bağlaç değiştirmek YETERLİ DEĞİL; anlam gerçekten tersine dönmeli. "Savunanlar", \
"Eleştirenler" gibi kalıplarla başlama. YALNIZCA geçerli bir JSON nesnesi döndür."""


def build_counterfactual_prompt(paragraph: str, claim_text: str, evidence_text: str,
                                old_rel: str) -> Dict[str, str]:
    new_rel = "çürütme" if old_rel == "support" else "destek"
    old = "destek" if old_rel == "support" else "çürütme"
    user = f"""Paragraf:
{paragraph}

Hedef iddia: {claim_text}
Kanıt (şu an {old}): {evidence_text}

Kanıtı, iddiaya {new_rel} olacak şekilde en az değişiklikle yeniden yaz.
Çıktı biçimi: {{"text": "..."}}"""
    return {"system": CF_SYSTEM, "user": user}
