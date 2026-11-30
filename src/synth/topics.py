"""
topics.py — Konu, metin türü ve yazar profili havuzları.

Çeşitlilik sentetik verinin genelleme değerini belirleyen ana etkendir.
Havuzlar alanlara göre dengelenmiştir; `--topics-file` ile dışarıdan
(ör. LLM ile genişletilmiş) bir konu listesi verilebilir.
"""

from typing import Dict, List

TOPICS: Dict[str, List[str]] = {
    "egitim": [
        "üniversite sınavının kaldırılması", "okullarda tek tip kıyafet", "ödevlerin kaldırılması",
        "yapay zekâ araçlarının sınavlarda kullanımı", "uzaktan eğitimin kalıcı hale gelmesi",
        "okul öncesi eğitimin zorunlu olması", "öğretmen performans değerlendirmesi",
        "üniversitelerde yabancı dilde eğitim", "kodlama dersinin zorunlu olması", "karne notlarının kaldırılması",
    ],
    "saglik": [
        "şeker vergisi", "aile hekimliğinde randevu sistemi", "tele-tıp uygulamaları",
        "antibiyotik reçetelerinin sınırlandırılması", "kapalı alanlarda sigara yasağının genişletilmesi",
        "aşı takviminin genişletilmesi", "özel hastanelere kamu desteği", "ruh sağlığı hizmetlerinin ücretsiz olması",
    ],
    "ekonomi": [
        "asgari ücretin yılda iki kez belirlenmesi", "dört günlük çalışma haftası", "nakit kullanımının azaltılması",
        "kripto varlıkların vergilendirilmesi", "kira artış sınırı", "emeklilik yaşının yükseltilmesi",
        "yerli üretime gümrük koruması", "evrensel temel gelir", "esnek çalışma saatleri",
    ],
    "kent_cevre": [
        "şehir merkezlerinde araç trafiğinin kısıtlanması", "bisiklet yollarının genişletilmesi",
        "plastik poşet ücreti", "sokak hayvanları için barınak politikası", "kentsel dönüşüm projeleri",
        "toplu taşımanın ücretsiz olması", "çatı tipi güneş panellerinin zorunlu olması",
        "su faturalarında kademeli tarife", "nükleer santral yatırımları", "kıyı alanlarında yapılaşma",
    ],
    "teknoloji": [
        "sosyal medyada yaş doğrulama", "yüz tanıma kameralarının kamusal alanda kullanımı",
        "yapay zekâ ile üretilen içeriklerin etiketlenmesi", "kişisel verilerin yurt dışına aktarımı",
        "e-devlet hizmetlerinin tamamen dijitalleşmesi", "elektrikli scooter düzenlemeleri",
        "çocuklar için akıllı telefon sınırlaması", "otonom araçların trafiğe çıkması",
    ],
    "hukuk_toplum": [
        "trafik cezalarının gelire göre belirlenmesi", "jüri sisteminin getirilmesi",
        "seçim kampanyası harcamalarına sınır", "zorunlu oy kullanma", "yerel yönetimlere daha fazla yetki",
        "kamu ihalelerinin canlı yayınlanması", "kamuda mülakatın kaldırılması",
    ],
    "kultur_spor": [
        "stadyumlarda deplasman yasağı", "müzelerin ücretsiz olması", "dizilerde reklam süresinin kısıtlanması",
        "e-sporun okul sporu sayılması", "yerel festivallere belediye desteği", "kütüphanelerin 7/24 açık olması",
    ],
    "tuketici_is": [
        "iade süresinin uzatılması", "kargo ücretlerine tavan", "teslimat robotları",
        "mağazalarda kasiyersiz ödeme", "uzaktan çalışanlara ek ödenek", "işe alımda yapay zekâ ile ön eleme",
    ],
}

GENRES: Dict[str, str] = {
    "kose_yazisi": "gazete köşe yazısı",
    "haber_analizi": "haber analizi",
    "forum": "çevrimiçi forum gönderisi",
    "ogrenci_kompozisyonu": "lise/üniversite öğrencisi kompozisyonu",
    "teknik_inceleme": "teknik inceleme / rapor özeti",
    "editor_mektubu": "okur mektubu",
    "akademik_tartisma": "akademik makalenin tartışma bölümü",
    "urun_yorumu": "uzun ürün/hizmet değerlendirmesi",
    "meclis_konusmasi": "yerel meclis konuşması tutanağı",
}

PERSONAS: List[str] = [
    "deneyimli bir ekonomi muhabiri", "emekli bir öğretmen", "üniversite son sınıf öğrencisi",
    "belediye meclis üyesi", "küçük işletme sahibi", "halk sağlığı uzmanı", "yazılım mühendisi",
    "çevre gönüllüsü", "iki çocuklu bir ebeveyn", "hukukçu", "spor yorumcusu", "şehir plancısı",
]

REGISTERS: List[str] = ["resmi", "yarı-resmi", "gündelik"]

EVIDENCE_TYPES: Dict[str, str] = {
    "istatistik": "sayısal veri veya oran içeren bir bulgu (gerçek kurum adı uydurmadan, ör. 'bir anket', 'belediye verileri')",
    "uzman_gorusu": "bir uzman grubunun veya meslek mensuplarının görüşü (gerçek kişi adı vermeden)",
    "analoji": "başka bir şehir/ülke/kurumdaki benzer bir uygulamayla karşılaştırma",
    "anekdot": "kişisel deneyim veya tanık olunan somut bir olay",
    "nedensel": "bir sonucun nedenini açıklayan mantıksal çıkarım",
    "kurum_raporu": "bir kurumun yayımladığı rapor/denetim bulgusu (genel ifadeyle)",
    "ornek": "iddiayı somutlaştıran bir örnek durum",
}


def all_topics() -> List[str]:
    return [t for ts in TOPICS.values() for t in ts]


def load_topics_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
