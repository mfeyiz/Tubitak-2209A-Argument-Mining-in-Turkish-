import json
import random
import os

topics = [
    "Otonom araçlar", "Yenilenebilir enerji", "Genetiği değiştirilmiş organizmalar (GDO)",
    "Kripto paraların yasallaşması", "Uzay madenciliği", "Suni et üretimi", "Evrensel temel gelir",
    "Uzaktan çalışma", "Zorunlu askerlik", "Plastik poşet yasağı", "Sosyal medya sansürü",
    "Okullarda akıllı telefon yasağı", "Aşı zorunluluğu", "Karbon vergisi", "Ötenazi hakkı",
    "Klonlama teknolojisi", "Özel okul teşvikleri", "Toplu taşımanın ücretsiz olması",
    "Seçim barajının düşürülmesi", "Yapay zeka telif hakları", "Dijital gözetim",
    "Sınavsız üniversite", "Kamu kurumlarının özelleştirilmesi", "Sigara satışının yasaklanması",
    "Robotik cerrahi", "Obezite vergisi", "İklim değişikliği eylem planları",
    "Drone ile kargo teslimatı", "Akıllı şehir projeleri", "Yerel yönetimlerin özerkliği",
    "Metaverse platformları", "Kök hücre tedavileri", "Genetik tarama testleri",
    "Yapay zekanın hukuki statüsü", "Elektrikli scooter düzenlemeleri", "Gıda israfı cezaları",
    "Sokak hayvanları rehabilitasyonu", "Vegan beslenme teşvikleri", "Şehir içi hız limitlerinin düşürülmesi",
    "Sosyal konut projeleri", "Kişisel verilerin ticari satışı", "Nakit paranın tamamen kaldırılması",
    "Zorunlu evsel geri dönüşüm", "Dijital hizmet vergisi", "Uzay turizmi",
    "Tarımsal teknoloji sübvansiyonları", "Uzaktan sağlık hizmetleri (Tele-tıp)",
    "İnternet erişiminin temel hak sayılması", "Hafta sonu mesai yasakları", "Oyun sektörüne yaş sınırları"
]

claim_templates = [
    "{topic} uygulamasının yaygınlaştırılması genel olarak doğru bir adımdır.",
    "{topic} politikasının sürdürülmesi çoğu durumda mantıklıdır.",
    "{topic} seçeneği mevcut duruma göre daha avantajlı görünüyor.",
    "{topic} yaklaşımı doğru tasarlanırsa toplum için yararlı olabilir.",
    "{topic} konusunda daha güçlü bir uygulamaya geçilmesi faydalı olur.",
    "{topic} hedefine yönelmek uzun vadede beklenen bir çözümdür."
]

support_templates = [
    "Savunanlar, bunun kullanıcı deneyimini ve kaynak kullanımını iyileştireceğini belirtiyor.",
    "Destekleyenler, bunun erişim ve fırsat eşitliğini artırdığını savunuyor.",
    "Uygulama doğru planlandığında zaman ve maliyet açısından verim sağlıyor.",
    "Benzer uygulamaların yapıldığı yerlerde kullanıcı memnuniyetinin arttığı görülüyor.",
    "Pilot denemelerde sistemin beklenenden daha düzenli çalıştığı raporlandı.",
    "Bunun uzun vadede daha öngörülebilir bir düzen kuracağı düşünülüyor.",
    "Düzenli yürütülmesi hâlinde erişim, hız veya kalite açısından artı değer yaratabilir.",
    "Kısa vadede bile ekonomik canlılık getireceğine dair güçlü kanıtlar bulunuyor."
]

attack_templates = [
    "Buna itiraz edenler, denetim ve eğitim desteği olmadan hedeflere ulaşılamayacağını savunuyor.",
    "Buna karşı çıkanlar ise altyapı eksikleri çözülmeden atılan adımların yeni sorunlar doğuracağını söylüyor.",
    "Öte yandan bazı uzmanlar, kararın aceleyle alınması hâlinde kalite kaybı yaşanabileceğini düşünüyor.",
    "Muhalif görüş, uygulamanın her kullanıcı grubu için aynı sonucu vermeyeceğini vurguluyor.",
    "Karşı argüman olarak, denetim zayıf olursa hedeflenen faydanın kısa sürede kaybolacağı belirtiliyor.",
    "Eleştiriler, uygulamanın kağıt üzerinde iyi görünse de pratikte eşitsiz sonuçlar üretebileceğine odaklanıyor.",
    "İlk yatırım ve bakım maliyetlerinin beklenenden yüksek olabileceği ifade ediliyor.",
    "Güvenlik ve mahremiyet ihlali ihtimali konusundaki toplumsal kaygılar tamamen ortadan kalkmış değil."
]

other_templates = [
    "Bu tartışma son aylarda belediyeler, okullar ve şirketler arasında daha görünür hâle geldi.",
    "Tartışma yalnızca teknik değil, aynı zamanda ekonomik ve sosyal bir boyut da taşıyor.",
    "Konu özellikle gençler ve şehir yaşamı üzerine yapılan tartışmalarda sık sık gündeme geliyor.",
    "Bu nedenle mesele çoğu zaman yalnızca tercih değil, planlama kapasitesi meselesi olarak ele alınıyor.",
    "Toplumsal farkındalık arttıkça bu meselenin daha fazla gündem olacağı öngörülüyor."
]

generated_data = []
start_id = 101 # İlk 100 verinle çakışmaması için

for i in range(300):
    topic = random.choice(topics)
    
    claim_text = random.choice(claim_templates).format(topic=topic)
    s_texts = random.sample(support_templates, 2)
    a_texts = random.sample(attack_templates, 2)
    
    has_other = random.random() < 0.3 # %30 ihtimalle diğer cümlesi olsun
    other_text = random.choice(other_templates) if has_other else ""
    
    # Tam metni birleştir
    full_text = f"{claim_text} {s_texts[0]} {s_texts[1]} {a_texts[0]} {a_texts[1]}"
    if has_other:
        full_text += f" {other_text}"
        
    record = {
        "id": start_id + i,
        "data": {
            "link": "",
            "type": random.choice(["opinion_forum", "editorial", "academic_forum", "news"]),
            "text": full_text,
            "claim": [{"id": "c1", "text": claim_text, "label": "claim"}],
            "Evidence": [
                {"id": "e1", "text": s_texts[0], "label": "evidence"},
                {"id": "e2", "text": s_texts[1], "label": "evidence"},
                {"id": "e3", "text": a_texts[0], "label": "evidence"},
                {"id": "e4", "text": a_texts[1], "label": "evidence"}
            ],
            "support": [
                {"from": "e1", "to": "c1"},
                {"from": "e2", "to": "c1"}
            ],
            "attack": [
                {"from": "e3", "to": "c1"},
                {"from": "e4", "to": "c1"}
            ],
            "topic": topic,
            "other": [{"id": "o1", "text": other_text, "label": "other"}] if has_other else []
        }
    }
    generated_data.append(record)

os.makedirs("data/raw", exist_ok=True)
output_path = "data/raw/synthetic_300_ornek.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(generated_data, f, ensure_ascii=False, indent=2)

print(f"Başarıyla 300 sentetik veri üretildi: {output_path}")
