import json
import random
import os

# 100 adet akademik, teknik ve güncel haber konusu
topics = [
    "Kuantum bilgisayarların siber güvenliğe etkisi", "Güneş rüzgarlarının uydu sistemlerine zararları",
    "Sentetik biyolojide etik düzenlemeler", "Yapay zeka algoritmalarında önyargı tespiti",
    "Giyilebilir sağlık teknolojilerinin veri gizliliği", "Evrensel temel gelirin enflasyona etkisi",
    "Okyanus asitlenmesinin mercan resiflerine zararı", "Mikroplastiklerin insan kanındaki birikimi",
    "Kripto para madenciliğinin karbon ayak izi", "Gen düzenleme (CRISPR) teknolojisinin tarımdaki yeri",
    "Nöroteknolojik beyin implantlarının riskleri", "Şehir planlamasında sünger şehir modeli",
    "Lityum iyon pillerin geri dönüşüm maliyetleri", "Otonom silah sistemlerinin uluslararası hukuktaki yeri",
    "Uzay çöplerinin yörünge güvenliğine tehdidi", "Dört günlük çalışma haftasının verimlilik analizi",
    "Dijital gözetim sistemlerinin insan haklarına etkisi", "Biyometrik yüz tanımanın kamusal alanda kullanımı",
    "Tele-tıp uygulamalarının tanı doğruluğundaki rolü", "Hibrit çalışma modellerinin kurumsal aidiyete etkisi",
    "Karanlık madde araştırmalarının astrofiziğe katkısı", "Derin deniz madenciliğinin ekolojik sonuçları",
    "Sıfır atık politikalarının yerel ekonomiye etkisi", "Agro-fotovoltaik tarımın arazi verimliliğine katkısı",
    "Robotik cerrahinin operasyonel hata oranlarına etkisi", "Sanal gerçeklik (VR) eğitiminin öğrenme hızına etkisi",
    "Obezite vergilerinin tüketici alışkanlıklarına etkisi", "Sosyal medya algoritmalarının yankı fanusu yaratması",
    "Karbon yakalama teknolojilerinin endüstriyel fizibilitesi", "Nükleer füzyonun enerji bağımsızlığındaki rolü",
    # (Daha fazla çeşitlilik için rastgelelik katmanları eklenecek)
]

# Konu havuzunu genişletmek için temel kelimeler
tech_terms = ["uygulamasının yaygınlaştırılması", "politikalarının entegrasyonu", "sistemlerinin kullanımı", "yaklaşımının benimsenmesi"]

def get_sentence(category, topic):
    """Her bir RST ilişkisi için çeşitli şablonlardan akademik bir cümle üretir."""
    
    if category == "Background":
        templates = [
            "{topic} konusu son yıllarda akademik araştırmaların ve kamu politikalarının merkezine yerleşmiştir.",
            "Günümüzde {topic} tartışmaları, hem teknolojik altyapı hem de etik sınırlar bağlamında yoğunlaşmaktadır.",
            "Son raporlar, {topic} ekseninde yaşanan gelişmelerin endüstriyel dinamikleri değiştirdiğini göstermektedir.",
            "Küresel ölçekte {topic} üzerine yapılan yatırımlar tarihi zirvelere ulaşmıştır."
        ]
        
    elif category == "Claim":
        templates = [
            "{topic} uzun vadeli stratejik planlamalarda kesinlikle önceliklendirilmelidir.",
            "Mevcut konjonktürde {topic} vazgeçilmez bir zorunluluk hâline gelmiştir.",
            "{topic} yönünde atılacak adımlar, toplumsal fayda açısından kritik bir eşiktir.",
            "Bu bağlamda, {topic} desteklenmeli ve yasal altyapısı acilen kurulmalıdır."
        ]
        
    elif category == "Evidence": # Nesnel, veriye dayalı
        templates = [
            "Uluslararası veri analizleri, bu yaklaşımın %40 oranında maliyet avantajı sağladığını kanıtlamaktadır.",
            "Son on yılda yapılan ampirik çalışmalar, söz konusu modelin hata payını minimize ettiğini göstermektedir.",
            "Saha deneylerinden elde edilen istatistiksel bulgular, sistemin verimliliği artırdığını ortaya koyuyor.",
            "Klinik/Teknik raporlar, bu değişimin çevresel ve ekonomik riskleri yarı yarıya indirdiğini belgeliyor."
        ]
        
    elif category == "Justify": # Mantıksal çıkarım
        templates = [
            "Çünkü bu entegrasyon, sistemdeki darboğazları aşarak süreçleri daha şeffaf bir yapıya kavuşturur.",
            "Mantıksal olarak bakıldığında, bu sistem mevcut hiyerarşik yapıdaki karar alma hızını doğrudan optimize edecektir.",
            "Dolayısıyla, kaynakların rasyonel kullanımı adına bu adımın atılması rasyonel bir gerekliliktir.",
            "Zira teknolojik kapasitenin artması, doğal olarak güvenlik açıklarının da kendi içinde çözülmesini sağlar."
        ]
        
    elif category == "Antithesis": # Karşıt görüş
        templates = [
            "Buna karşı çıkan akademisyenler, altyapı yetersizlikleri nedeniyle uygulamanın çökeceğini iddia etmektedir.",
            "Karşıt bir argüman olarak, bu değişimin sosyo-ekonomik eşitsizlikleri daha da derinleştireceği savunulmaktadır.",
            "Öte yandan bazı uzmanlar, hızlı bir geçişin sistemde telafisi imkansız güvenlik zafiyetleri yaratacağını öne sürüyor.",
            "Bunun aksine muhalifler, projenin sadece belirli bir azınlığın çıkarına hizmet edeceğini vurguluyor."
        ]
        
    elif category == "Concession": # Ödün (Karşıtlığı kabul etme)
        templates = [
            "Elbette, başlangıç aşamasında ciddi bir finansal yük getireceği gerçeği yadsınamaz.",
            "Her ne kadar kısa vadede adaptasyon sorunları yaşanacak olsa da,",
            "Karşıt görüşlerin haklılık payı olduğu ve bazı iş kollarında daralmaya yol açacağı kabul edilse bile,",
            "Bu eleştirilerde doğruluk payı bulunmasına ve geçiş sürecinin sancılı geçecek olmasına rağmen,"
        ]
        
    elif category == "Rebuttal": # Çürütme (Karşıtlığı çürütme)
        templates = [
            "Ancak, muhaliflerin sunduğu bu risk analizleri eski ve geçerliliğini yitirmiş verilere dayanmaktadır.",
            "Fakat bu eleştiriler, sistemin sahip olduğu yeni nesil oto-kontrol mekanizmalarını tamamen göz ardı etmektedir.",
            "Ne var ki, felaket senaryoları çizen bu karşıt argümanlar hiçbir ampirik testle doğrulanabilmiş değildir.",
            "Buna rağmen, ortaya atılan güvenlik kaygılarının yapay bir panik ortamı yaratmaktan öteye gitmediği açıktır."
        ]
        
    return random.choice(templates).format(topic=topic)

dataset = []
start_id = 1

for i in range(2000):
    # Çeşitlilik için konuyu hafifçe değiştir
    base_topic = random.choice(topics)
    topic = f"{base_topic} {random.choice(tech_terms)}" if random.random() > 0.5 else base_topic
    
    # Cümleleri üret
    bg_text = get_sentence("Background", topic)
    claim_text = get_sentence("Claim", topic)
    ev_text = get_sentence("Evidence", topic)
    just_text = get_sentence("Justify", topic)
    anti_text = get_sentence("Antithesis", topic)
    conc_text = get_sentence("Concession", topic)
    reb_text = get_sentence("Rebuttal", topic)
    
    # Rastgele sıralama oluştur (ama claim genelde ortada/başta olur)
    # Background her zaman başta
    # Concession ve Claim arka arkaya (Her ne kadar X olsa da, Claim)
    
    text_blocks = [
        {"id": "c1", "text": claim_text, "label": "Claim"},
        {"id": "p1", "text": ev_text, "label": "Premise"},
        {"id": "p2", "text": just_text, "label": "Premise"},
        {"id": "p3", "text": anti_text, "label": "Premise"},
        {"id": "p4", "text": conc_text, "label": "Premise"},
        {"id": "p5", "text": reb_text, "label": "Premise"},
        {"id": "b1", "text": bg_text, "label": "Background"}
    ]
    
    # İlişkiler (RST)
    relations = [
        {"from": "p1", "to": "c1", "type": "Evidence"},   # Kanıt -> Claim'i destekler
        {"from": "p2", "to": "c1", "type": "Justify"},    # Mantıksal -> Claim'i gerekçelendirir
        {"from": "p3", "to": "c1", "type": "Antithesis"}, # Karşıt -> Claim'e zıttır
        {"from": "p4", "to": "c1", "type": "Concession"}, # Ödün -> Claim'i zayıflatır ama kabul eder
        {"from": "p5", "to": "p3", "type": "Rebuttal"}    # Çürütme -> Karşıt argümana (p3) saldırır! (Zincirleme)
    ]
    
    # Tam metni mantıklı bir sırayla diz (Background -> Concession -> Claim -> Justify -> Evidence -> Antithesis -> Rebuttal)
    full_text = f"{bg_text} {conc_text} {claim_text} {just_text} {ev_text} {anti_text} {reb_text}"
    
    record = {
        "id": start_id + i,
        "data": {
            "link": "",
            "type": random.choice(["academic_forum", "news_editorial", "research_paper"]),
            "text": full_text,
            "components": text_blocks,
            "relations": relations,
            "topic": topic
        }
    }
    dataset.append(record)

# Kaydet
os.makedirs("v2_rst/data/raw", exist_ok=True)
output_path = "v2_rst/data/raw/rst_2000_ornek.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"✅ Başarıyla 2000 adet RST dengeli sentetik veri üretildi: {output_path}")
print(f"📊 Bileşen Dağılımı:")
print(f"   - Claim: 2000\n   - Premise: 10000\n   - Background: 2000")
print(f"🔗 İlişki Dağılımı:")
print(f"   - Evidence: 2000\n   - Justify: 2000\n   - Antithesis: 2000\n   - Concession: 2000\n   - Rebuttal: 2000")
