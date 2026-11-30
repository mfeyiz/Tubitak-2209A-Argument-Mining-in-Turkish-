# Türkçe Argüman Madenciliği — SOTA Yol Haritası ve Ontoloji / Nöro-Sembolik YZ Araştırması

> **Kapsam:** Bu belge (1) mevcut modelin neden beklenen şekilde çalışmadığını kod ve veri düzeyinde teşhis eder, (2) modeli Türkçe için *state-of-the-art* seviyeye taşıyacak fazlara ayrılmış bir plan önerir, (3) projeye eklenebilecek ontoloji ve nöro-sembolik YZ bileşenlerini literatüre dayanarak ayrıntılı biçimde inceler.
>
> **Tarih:** Kasım 2026 · **İlgili kod:** `src/`, `notebooks/`, proje öneri formu (TÜBİTAK 2209-A)

---

## 0. Yönetici Özeti

| # | Bulgu / Öneri | Etki |
|---|---|---|
| 1 | **Asıl sorun model değil, veri.** 100 "gerçek" örnekte 550 cümlenin yalnızca **132'si benzersiz**; test setindeki kanıt cümlelerinin **%97'si eğitim setinde birebir geçiyor**. Raporlanan F1 = 1.00 ezberin ölçüsüdür, genellemenin değil. Gerçek metinde düşük performans bundan kaynaklanıyor. | Kritik |
| 2 | Her paragrafta tam olarak **1 iddia + 4 kanıt** var (e1,e2 → destek; e3,e4 → çürütme). Model "Karşı…", "Buna…", "Eleştiriler…" gibi **ilk kelime kısayollarını** öğreniyor. | Kritik |
| 3 | `none` (tarafsız) ilişki sınıfı **hiç oluşmuyor** (tek iddia olduğu için tüm çiftler etiketli). Model tahminde her çifti destek/çürütme olarak işaretlemek zorunda. | Kritik |
| 4 | Öneri formunda vaat edilen EDU segmentasyonu, İ→İ ilişkileri, k_back/k_fwd aday kısıtı, sınıf ağırlıklandırma, hard-negative, baseline'lar, k-fold ve IAA **henüz kodda yok**. | Yüksek |
| 5 | SOTA'ya giden yol: **(a)** sızıntısız değerlendirme → **(b)** gerçek + çapraz-dilli + LLM-destekli veri → **(c)** bağlam-farkında ortak (joint) model + LLM kolu → **(d)** ontoloji kısıtları ve formal argümantasyon akıl yürütmesiyle nöro-sembolik katman. | — |
| 6 | Nöro-sembolik katman bu proje için hem **performans** (küçük veride kısıt bilgisi = ücretsiz veri), hem **tutarlılık** (geçerli argüman grafı garantisi), hem de **özgün katkı** (Türkçe ek-tabanlı bağlaçların sembolik öncül olarak kullanımı, AIF-uyumlu ilk Türkçe derlem) sağlar. | Yüksek |

---

## 1. Teşhis: Model Neden "İstenildiği Kadar İyi" Çalışmıyor?

### 1.1 Veri düzeyindeki sorunlar (en büyük etken)

Git geçmişindeki veri dosyaları (`a6315e5`, `5e4119c`) üzerinde yapılan ölçümler:

| Ölçüm | real100 | real100 + synthetic300 |
|---|---|---|
| Toplam bileşen cümlesi | 550 | 2136 |
| Benzersiz cümle | **132** | **328** |
| Test *Evidence* cümlelerinin train'de birebir bulunma oranı | **%97** | **%99** |
| Test *Other* cümlelerinin train'de birebir bulunma oranı | %100 | %100 |
| Paragraf yapısı (iddia, kanıt) | her kayıtta **(1, 4)** | her kayıtta (1, 4) |

**İddia kalıpları** — 100 iddianın 100'ü 5–6 şablondan biri: *"… uygulamasının yaygınlaştırılması genel olarak doğru bir adımdır"* (24), *"… yaklaşımı doğru tasarlanırsa toplum için yararlı olabilir"* (23) vb.

**Çürütme kanıtlarının ilk kelimesi:** "Karşı" (55), "Buna" (43), "Öte" (30), "Eleştiriler," (28)…
**Destek kanıtlarının ilk kelimesi:** "Savunanlar," (31), "Uygulamanın" (29), "Benzer" (24)…

➡️ Sonuç: `split_dataset()` paragraf (`source_id`) bazında bölse de **aynı şablon cümleler farklı paragraflarda tekrarlandığı için** test seti fiilen eğitim setinin kopyası. V2 RST setinde (2000 sentetik) her etiket sabit 4 şablondan geldiği için 1.00 skoru da aynı nedenle anlamsız. Gerçek bir köşe yazısında bu kalıplar bulunmadığından model "bilmediği" bir dağılımla karşılaşıyor (**dağılım kayması**).

### 1.2 Kod düzeyindeki sorunlar

| Dosya:satır | Sorun | Sonuç |
|---|---|---|
| `src/data_utils.py:178-195` | `none` çiftleri yalnızca etiketsiz (kanıt, iddia) çiftlerinden üretiliyor; tek iddialı paragrafta hiç oluşmuyor. | `none` desteği = 0; macro-F1 raporu yanıltıcı (0.66 görünen değer, aslında 2 sınıf). |
| `src/data_utils.py:206-233` | Paragraf bazlı bölme var ama metin tekrarı/şablon kontrolü yok; tek sabit bölme (k-fold yok). | Sızıntı + yüksek varyans. |
| `src/data_utils.py:73-126` | Bileşenler **bağlamdan kopuk** tek cümle olarak sınıflanıyor; konum, paragraf bağlamı, söylem belirteci kullanılmıyor. | İddia/kanıt ayrımı bağlama bağlı olduğundan gerçek metinde zayıf. |
| `src/train_relation.py:55-81` | Çift yalnızca `(claim, evidence)`; paragraf bağlamı, mesafe, yön yok. İ→İ ilişkisi yok. | Gerçek argüman grafı (zincir, karşı-çürütme) modellenemiyor. |
| `src/train_*.py` | Sınıf ağırlığı / focal loss yok, tek seed, 5 epoch, uncased modeller. | Küçük veride kararsızlık, büyük/küçük harf bilgisinin (özel isim, kurum) kaybı. |
| `src/train_*.py:84` | `evaluate.load()` internet gerektirir; metrikler zaten scikit-learn ile hesaplanabilir. | Çevrimdışı ortamda kırılgan. |
| `src/predict.py:52-64` | Regex tabanlı cümle bölme; EDU segmentasyonu yok; "Dr. Ahmet", "%3.5", kısaltmalarda hatalı. | Öneri formundaki EDU düzeyi hedefi karşılanmıyor. |
| `src/predict.py:185-210` | Her (iddia, kanıt) çifti için ayrı ileri geçiş (batch yok), O(n²). | Yavaş çıkarım. |
| `src/predict.py:245-247` | Güveni eşik altı olan iddia/kanıt "other"a atılıyor ama ilişki aşamasında global tutarlılık yok. | Tutarsız graf (ör. hiç iddiası olmayan paragrafta kanıt). |
| `MODEL_MAP` | İki dosyada kopyalanmış. | Bakım zorluğu. |

### 1.3 Değerlendirme düzeyindeki sorunlar
- Yalnızca **oracle** (altın segmentasyon) değerlendirme var; **uçtan-uca** (pipeline) skor yok.
- Öneri formundaki **baseline'lar** (en yakın iddia, ilk iddia, çoğunluk sınıfı) yok → H4 test edilemiyor.
- Güven aralığı / anlamlılık testi yok; tek koşu.

---

## 2. "SOTA" Ne Demek? Hedef Tanımı

Türkçe EDU-düzeyi argüman madenciliği için kamuya açık bir benchmark **bulunmadığından** (TrClaim-19 kontrol edilmeye değer iddia tespiti içindir; Multilingual UKP korpusunun Türkçesi makine çevirisi ve cümle düzeyi duruş etiketidir), "SOTA" şu üç ölçütle tanımlanmalıdır:

1. **Kendi altın veri setinizde** (gerçek, çift-kör etiketli, sızıntısız test) tüm güçlü baseline'ları (BERTurk, XLM-R, sıfır/az-örnekli LLM, ince-ayarlı LLM) istatistiksel olarak anlamlı biçimde geçmek.
2. **Çapraz-dilli kontrol:** Aynı mimarinin İngilizce standart setlerde (AAEC/PE, CDCP, AbstRCT) yayımlanmış sonuçlarla rekabetçi olduğunu göstermek (mimarinin "doğru" kurulduğunun kanıtı).
3. **Uçtan-uca** (ham metin → graf) skorunu raporlamak; literatürde bu ayar en zor ve en değerli olanıdır.

**Önerilen metrik seti:**

| Görev | Metrik |
|---|---|
| EDU segmentasyonu | Boundary-F1 (tam / kısmi eşleşme) |
| Bileşen | Macro-F1 (İ/K/D), sınıf başına F1 |
| İlişki (oracle) | Macro-F1 (D/Ç/T), Edge-F1 (yalnız D+Ç) |
| Uçtan-uca | Component-F1 ve Relation-F1 (span eşleşmeli, Eger vd. 2017 / Ye & Teufel 2021 tarzı) |
| Graf | Tutarlılık oranı (kısıt ihlali yüzdesi), ağaç/ DAG geçerliliği |
| İstatistik | 5×seed × 5-fold ortalama ± std, bootstrap %95 GA, eşleştirilmiş permütasyon/ McNemar testi |

---

## 3. SOTA Yol Haritası (Fazlar)

```
Faz 0  Değerlendirme altyapısı (1–2 hafta)        ← her şeyden önce
Faz 1  Veri: gerçek + çapraz-dilli + LLM-destekli (4–8 hafta, paralel)
Faz 2  Modelleme: encoder yükseltme → bağlamsal ortak model → LLM kolu (4–6 hafta)
Faz 3  Nöro-sembolik katman: kısıtlı çıkarım → kısıtla eğitim → formal akıl yürütme (4–6 hafta)
Faz 4  Ablasyon, istatistik, yayın ve dağıtım (2–4 hafta)
```

### Faz 0 — Güvenilir değerlendirme (önce ölç, sonra iyileştir)

1. **Sızıntısız bölme**
   - Normalize edilmiş metinle tekilleştirme (`casefold`, noktalama temizliği); aynı cümle iki split'te olamaz.
   - **Grup bölmesi:** `GroupKFold` grubu = konu (topic) **ve** şablon kümesi (TF-IDF/embedding kosinüs > 0.9 olan cümleler aynı grup).
   - "Leave-genre-out" ek testi (ör. köşe yazısında eğit, haberde test et).
2. **OOD altın test seti:** Hemen şimdi **30–50 gerçek paragraf** (köşe yazısı, teyit analizi, forum) elle etiketlenip **dokunulmaz test** olarak ayrılmalı. Tüm kararlar bu sete göre verilecek.
3. **`none` sınıfını doğru üret:** Paragraf içindeki tüm aday (kaynak, hedef) çiftleri — K→İ ve İ→İ — öneri formundaki `k_back=2, k_fwd=1` kısıtıyla; etiketsiz olanlar `none`. Gerçek dağılım korunmalı (dengesizlik kayıp fonksiyonuyla çözülür, örnek atarak değil).
4. **Baseline'lar** (H4 için zorunlu):
   - Çoğunluk sınıfı; *ilk-iddia*; *en-yakın-iddia*; konum kuralı (ilk cümle = iddia).
   - **Söylem belirteci kuralı:** "ancak, fakat, oysa, buna rağmen, -mesine rağmen" → çürütme; "çünkü, zira, bu nedenle, -dığı için" → destek.
   - TF-IDF + Lojistik Regresyon.
   - Sıfır-örnekli / az-örnekli LLM (JSON çıktılı istem).
5. **Deney takibi:** Weights & Biases veya MLflow; her koşuda config + git hash + seed kaydı.
6. Uçtan-uca değerlendirme betiği (span eşleşmeli, %50 örtüşme ve tam eşleşme).

> ⚠️ Faz 0 bittiğinde mevcut modelin gerçek skorunun **çok düşeceğini** beklemelisiniz. Bu bir gerileme değil, ilk dürüst ölçümdür.

### Faz 1 — Veri (en büyük kaldıraç)

**1a. Gerçek altın veri (öneri formu İP1–İP2)**
- Kaynaklar: köşe yazıları, Teyit.org / Doğruluk Payı analizleri (çürütme yoğun), TBMM tutanakları, akademik forum/tez tartışma bölümleri, öğrenci kompozisyonları, ürün incelemeleri. Telif için yalnızca paragraf + kaynak URL + lisans notu saklayın.
- **Çeşitlilik kuralları:** paragraf başına değişken sayıda iddia (0–3), kanıt (0–6), örtük (bağlaçsız) ilişkiler, İ→İ ilişkileri, zincirleme çürütme (rebuttal → attack).
- Label Studio "span + relation" şablonu; haftalık IAA (Cohen κ, Krippendorff α, Boundary-F1, Edge-F1).
- **Hedef:** ≥ 400 paragraf (~3–4k EDU, ~2–3k ilişki adayı).

**1b. LLM-destekli ön-etiketleme + aktif öğrenme (etiketleme maliyetini ~2–3× azaltır)**
- Güçlü bir LLM ile ön-etiket (gümüş) üret → insan **düzeltir** (sıfırdan etiketlemez).
- Belirsizlik örneklemesi (entropi / komite anlaşmazlığı) ile hangi paragrafın etiketleneceğini model seçsin.
- LLM-insan uyumunu ayrıca raporlayın (ilginç bir yan bulgu, yayınlanabilir).

**1c. Çapraz-dilli aktarım (Türkçe veri azken önceden eğitim)**
- İngilizce argüman derlemleri: **PE/AAEC** (Stab & Gurevych), **CDCP**, **AbstRCT**, **Argumentative Microtexts**, **UKP Sentential AM** (Türkçe MT sürümü mevcut).
- Yüksek kaliteli LLM ile Türkçeye çeviri + **span projeksiyonu** (çeviride `<C1>…</C1>` işaretçileri tutularak).
- **Ara-görev eğitimi:** NLI-TR (SNLI-TR / MultiNLI-TR, Budur vd. 2020) — *entailment ≈ destek, contradiction ≈ çürütme*; ilişki modeline çok etkili bir ısınma.
- Eğitim şeması: `MT-İngilizce AM + NLI-TR` → `Türkçe gümüş` → `Türkçe altın` (kademeli ince ayar).

**1d. Sentetik veriyi *doğru* üretmek** — ✅ uygulandı: `src/synth/` ([ayrıntılar](SENTETIK_VERI_HATTI.md))
- Şablon değil, LLM ile **çeşitli tür, uzunluk, yapı** kontrollü üretim; her paragraf için yapı şeması önce örneklenir, metin sonra yazdırılır.
- **Karşı-olgusal (counterfactual) minimal çiftler:** Aynı kanıtta bağlacı değiştir ("Ancak" ↔ "Üstelik") ama anlamı koru/ters çevir → modelin kısayol yerine anlamı öğrenmesini zorlar.
- **Bağlaç silme artırımı:** Eğitimde %30 olasılıkla baştaki söylem belirtecini sil (örtük ilişkileri öğrenmek için).
- Sentetik veri **hiçbir zaman test setine girmez**; oranı altın verinin ≤ 2 katı ile sınırlı tutun ve ablasyonla katkısını ölçün.

### Faz 2 — Modelleme

**2a. Encoder yükseltmesi (düşük maliyet, hızlı kazanç)**

| Aday | Not |
|---|---|
| BERTurk cased (`dbmdz/bert-base-turkish-cased`, 128k varyantı) | Öneri formundaki referans model; mutlaka baseline olarak. |
| **TabiBERT** (ModernBERT mimarisi, 8k bağlam) | TabiBench'te BERTurk'ü geçtiği raporlanıyor; uzun paragraf bağlamı için uygun. |
| **YTU COSMOS ModernBERT-TR** | TabiBench'te TabiBERT ile başa baş. |
| XLM-R large, mDeBERTa-v3 | Çapraz-dilli aktarım (Faz 1c) için en uygun; İngilizce AM verisiyle ortak eğitim. |

TabiBERT / ModernBERT-TR / MoganBert-TR farkları TabiBench'te ~1 puan içinde ve tek-koşulu; **kendi verinizde çok-seed karşılaştırma** yapmadan seçim yapmayın.

Eğitim reçetesi: LR ∈ {1e-5, 2e-5, 3e-5}, 10–20 epoch + erken durdurma, katman bazlı LR azaltımı (LLRD 0.9), warmup %10, R-Drop veya multi-sample dropout, 5 seed ortalaması, sınıf ağırlıklı CE veya focal loss (γ=2), en iyi 3–5 seed'in **ensemble**'ı.

**2b. Bağlam-farkında bileşen modeli**
- Tek cümle yerine **tüm paragrafı** kodla; her EDU'yu işaretçilerle sar: `[E1] … [/E1] [E2] … [/E2]` ve işaretçi/ortalama havuzlama ile EDU temsili al.
- Ek öznitelikler: göreli konum, paragraf başı/sonu, söylem belirteci tipi (TDB sınıfı), sayı/yüzde/alıntı fiili ("belirtti", "açıkladı") varlığı.
- **EDU segmentasyonu** aynı encoder üzerinde **BIO token sınıflandırma** olarak eklenir (`B-CLAIM, I-CLAIM, B-EVID, …`) → hem segmentasyon hem sınıflama tek modelde.

**2c. İlişki modeli: bağımsız çiftten ortak grafa**
1. *Bağlamsal cross-encoder:* `[CLS] paragraf (kaynak ve hedef işaretli) [SEP]` + mesafe/yön gömmeleri.
2. **Biaffine ilişki puanlayıcı** (Ye & Teufel 2021, Morio vd. 2020): tüm EDU çiftleri için tek geçişte skor matrisi; çıkarımı O(n²) ileri geçişten O(1)'e indirir.
3. **Ortak (joint) çok-görevli model:** paylaşımlı encoder + (i) BIO segmentasyon, (ii) bileşen, (iii) bağlantı (link var/yok), (iv) ilişki tipi başlıkları. Kayıp ağırlıkları belirsizlik-tabanlı (Kendall vd. 2018) veya ızgara aramasıyla.
4. **Duruş ayrıştırması (opsiyonel):** ilişki = f(duruş(kaynak, konu), duruş(hedef, konu)) — çürütme verisi azken genelleme sağlar.
5. Aday kısıtı `k_back=2, k_fwd=1` + **hard negative** örnekleme (aynı paragrafta, sözcüksel olarak benzer ama ilişkisiz çiftler).

**2d. LLM kolu (2025–2026 literatürünün ana akımı)**
- **İnce-ayarlı açık LLM:** 7–9B sınıfı (Qwen / Gemma / Llama ailesi veya Türkçe ince ayarlı türevleri; güncel Türkçe sıralama için TurkBench / Cetvel lider tablolarına bakın) QLoRA ile, çıktı = JSON argüman grafı. Cabessa vd. (COLING 2025) ince-ayarlı LLM'lerin bileşen + ilişki görevlerinde önceki benchmark'ları geçtiğini raporluyor.
- Uyarı: Güncel çalışmalar tek-geçişli uçtan-uca LLM'lerin hâlâ küresel tutarlılık ve uzun-menzil yapıda zorlandığını, bazı ayarlarda iyi ayarlanmış **pipeline**'ın önde olduğunu gösteriyor → **ikisini de deneyin**, ayrıca LLM çıktısını Faz 3'teki sembolik denetleyiciden geçirin.
- **JSON şemasıyla kısıtlı çözümleme** (grammar-constrained decoding) → geçersiz çıktı sıfır.
- **Damıtma (distillation):** LLM öğretmen → encoder öğrenci (Chrome eklentisi için hızlı model).
- Self-consistency (k örnek, çoğunluk oyu) ve az-örnekli istemde **benzer örnek getirme** (retrieval-augmented few-shot).

**2e. Kalibrasyon ve karar**
- Sıcaklık ölçekleme; `none` için doğrulama setinde ayarlanan eşik; ensemble ortalaması.

### Faz 3 — Nöro-sembolik katman
Ayrıntısı Bölüm 4'te. Uygulama sırası: **(1) kısıtlı ILP çıkarımı → (2) semantik kayıp ile eğitim → (3) QBAF ile argüman gücü → (4) ontoloji/AIF dışa aktarımı.**

### Faz 4 — Ablasyon, yayın, dağıtım
- Ablasyon tablosu (Bölüm 5).
- `predict.py`: batch'li ilişki çıkarımı, EDU segmentleyici, ILP son-işleme, ONNX/int8 dışa aktarım.
- Veri seti + kılavuz + model: Hugging Face Hub (açık lisans) ve AIFdb formatında.

---

## 4. Ontoloji ve Nöro-Sembolik YZ: Detaylı Araştırma

### 4.1 Neden bu projeye uygun?
1. **Küçük veri:** 400 paragraf derin model için az. Alan bilgisi (kurallar, kısıtlar, ontoloji) eğitim sinyali yerine geçer — "bedava veri".
2. **Yapısal geçerlilik:** Argüman grafı kurallara tabidir (iddia olmayan bir düğüme destek verilmez, döngü olmaz…). Saf sinir ağı bunu garanti etmez; sembolik çıkarım eder.
3. **Açıklanabilirlik ve dezenformasyon hedefi:** Öneri formunun "teyit mekanizmaları" motivasyonu, sonucun *neden* öyle olduğunu gösteren formal akıl yürütme (hangi kanıt hangi iddiayı ne kadar zayıflatıyor) ile çok daha güçlü olur.
4. **Özgün katkı:** Türkçede argüman madenciliği + ontoloji + nöro-sembolik birleşimi literatürde boş bir alan.

### 4.2 Ontoloji katmanı

#### 4.2.1 Mevcut argüman ontolojileri ve kuramları

| Kaynak | İçerik | Projeye katkısı |
|---|---|---|
| **AIF – Argument Interchange Format** (Chesñevar, Rahwan, Reed vd.) | I-node (bilgi/önerme), S-node: RA (çıkarım = destek), CA (çatışma = çürütme), PA (tercih). | Veri setinizi uluslararası standartta (AIFdb, OVA araçları) yayınlamak; İ/K → I-node, destek → RA, çürütme → CA eşlemesi doğrudan. |
| **AIF + Walton şemaları, OWL-DL** (Rahwan vd. 2011, KER) | Şemaların sınıf olarak modellenmesi, OWL akıl yürütmesiyle **otomatik şema ve örnek sınıflandırma**, zincirlerde dolaylı destek çıkarımı, kritik soru çıkarımı. | Kanıt alt-tiplerini (uzman görüşü, analoji…) ontoloji ile sınıflama ve "kritik soru" üretimi. |
| **AIF ↔ ASPIC+** (Bex, Modgil, Prakken, Reed) | AIF graflarının yapılandırılmış argümantasyon mantığına çevrimi. | Formal kabul edilebilirlik hesabı. |
| **Toulmin modeli** | Claim, Data, Warrant, Backing, Qualifier, Rebuttal. | İ/K/D şemasının ince taneli genişlemesi; "qualifier" (muhtemelen, kesinlikle) Türkçede kiplik ekleriyle (-ebil, -malı, -dır) ilişkilendirilebilir. |
| **Walton argümantasyon şemaları** | ~60 şema + kritik sorular: uzman görüşü, sonuçlar, analoji, neden-sonuç, popüler görüş, örnek… | Kanıt tipi sınıflaması; mevcut verideki "Benzer uygulamaların yapıldığı yerlerde…" = *Analojiden*, "Uzmanlara göre…" = *Uzman görüşünden*. |
| **Kanıt tipolojisi** (Rinott vd. 2015) | Study / Expert / Anecdotal. | Basit ama etkili kanıt alt-sınıfı; dezenformasyon için "kanıt kalitesi" sinyali. |
| **RST** (Mann & Thompson 1988) | Evidence, Justify, Antithesis, Concession, Background… | Projenizin V2 RST denemesiyle uyumlu; argüman ilişkileriyle eşlenebilir (Antithesis/Concession → çürütme ailesi). |
| **Türkçe Söylem Bankası (TDB 1.2)** (Zeyrek & Er) | PDTB-tarzı açık/örtük söylem ilişkileri ve anlamları; Türkçeye özgü **ek ve edat bağlaçları** (-ince, -dığı için, -mesine rağmen). | **En güçlü Türkçe-özgü sembolik kaynak**; bağlaç → ilişki öncülü. |

#### 4.2.2 Önerilen: *TürkArg Ontolojisi (TAO)* — OWL 2

Katmanlar:
1. **Çekirdek (AIF hizalı):** `tao:ArgumentUnit` ⊑ `aif:I-Node`; `tao:Claim`, `tao:Evidence`, `tao:Other`; `tao:Support` ⊑ `aif:RA-Node`; `tao:Attack` ⊑ `aif:CA-Node`.
2. **Kanıt tipolojisi:** `tao:StatisticalEvidence`, `tao:ExpertOpinion`, `tao:Analogy`, `tao:Anecdote`, `tao:CausalExplanation`, `tao:InstitutionalReport` (Walton + Rinott eşlemeli).
3. **Türkçe söylem sözlüğü (bireyler):** her bağlaç bir birey; `tao:hasSense` (TDB/PDTB 3.0 anlam hiyerarşisi), `tao:relationPrior` (destek/çürütme olasılığı, veriden öğrenilir), `tao:morphologicalForm` (sözcük / ek / edat).
4. **Kiplik/qualifier:** `-ebil-` (olasılık), `-malı/-meli` (zorunluluk/normatif iddia), `-dır` (kesinlik), "belki, muhtemelen, kesinlikle".
5. **Alan bilgisi bağlantısı:** konu ve varlıkları Wikidata Q-kimliklerine bağlama; KeNet (Türkçe WordNet) zıt anlamlılık ilişkileri.

Örnek (Turtle):

```turtle
@prefix tao: <https://w3id.org/tao#> .
@prefix aif: <http://www.arg.dundee.ac.uk/aif#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

tao:Claim     rdfs:subClassOf aif:I-Node .
tao:Evidence  rdfs:subClassOf aif:I-Node .
tao:Support   rdfs:subClassOf aif:RA-Node .
tao:Attack    rdfs:subClassOf aif:CA-Node .

tao:hasTarget a owl:ObjectProperty ;
    rdfs:domain [ owl:unionOf (tao:Support tao:Attack) ] ;
    rdfs:range  tao:Claim .                       # ilişkinin hedefi daima iddia

tao:ExpertOpinion rdfs:subClassOf tao:Evidence ;
    tao:criticalQuestion "Kaynak gerçekten bu alanda uzman mı?"@tr ,
                         "Diğer uzmanlar aynı görüşte mi?"@tr .

tao:conn_mesineRagmen a tao:DiscourseConnective ;
    tao:morphologicalForm "-mesine rağmen" ;
    tao:hasSense tao:Comparison.Concession ;
    tao:relationPrior [ tao:attack 0.72 ; tao:support 0.18 ] .   # değerler veriden öğrenilir
```

**SHACL** ile graf doğrulama: model çıktısı RDF'e çevrilir ve şekil kurallarına (`sh:minCount 1` iddia, hedef sınıfı = Claim, döngüsüzlük için SPARQL kısıtı) karşı denetlenir. İhlaller hem hata analizi metriği hem de LLM için "onarım" istemine girdi olur.

**Kazanımlar:** (i) veri setini AIF/AIFdb uyumlu yayınlama (yaygın etki), (ii) sembolik kuralların tek kaynağı, (iii) kanıt tipi / kritik soru ile açıklanabilir çıktı (Chrome eklentisinde "bu kanıt uzman görüşüne dayanıyor; sorulması gereken: …").

### 4.3 Nöro-sembolik yöntemler: projeye nasıl takılır?

Aşağıda maliyet ↑ sırasıyla, her birinin projedeki somut karşılığı:

#### (A) Sembolik bilgiyi girdiye enjekte etme — *en ucuz*
- Bağlaç tipini, kiplik ekini, kanıt-tipi ipuçlarını özel token olarak ekle: `[CONN=CONCESSION] Her ne kadar … [MOD=POSSIBILITY]`.
- Öneri formundaki "Yapısal/Söylem İpuçları" bağımsız değişkenlerinin doğrudan uygulaması.

#### (B) Kısıtlı çıkarım: Tamsayı Doğrusal Programlama (ILP) — *en yüksek fayda/maliyet*
Stab & Gurevych (2017) ve Persing & Ng (2016) ILP ile bileşen ve ilişki tahminlerini **ortak ve tutarlı** hale getirerek bağımsız sınıflandırıcılara göre kazanç raporlamıştır; Niculae vd. (2017) aynı fikri yapılandırılmış SVM/RNN ve faktör grafıyla kurmuştur.

Değişkenler: `c[i,k] ∈ {0,1}` (EDU i, sınıf k), `r[i,j,t] ∈ {0,1}` (i→j, tip t).
Amaç: `max Σ log p(c) · c + Σ log p(r) · r`
Kısıtlar:
```
Σ_k c[i,k] = 1                                  # her EDU tek sınıf
r[i,j,t] ≤ c[j,CLAIM]                           # hedef iddia olmalı
r[i,j,t] ≤ c[i,CLAIM] + c[i,EVID]               # kaynak D(iğer) olamaz
Σ_{j,t∈{sup,att}} r[i,j,t] ≤ 1                  # her kaynak en fazla bir hedef (ağaç varsayımı)
r[i,i,·] = 0 ;  |i−j| sınırı (k_back=2, k_fwd=1)
Σ_i c[i,CLAIM] ≥ 1  (argümantatif paragraflarda)
döngüsüzlük: MTZ kısıtları veya ağaç için Chu-Liu-Edmonds
```
Araç: `PuLP`/`OR-Tools` (paragraf başına milisaniyeler). **Eğitim gerektirmez**, `predict.py`'ye son-işleme olarak eklenir; uçtan-uca skorda tipik olarak en büyük tek sıçramayı sağlar.

#### (C) Kısıtlarla eğitim — mantığı kayıp fonksiyonuna gömmek
- **Semantik kayıp** (Xu vd. 2018): Kısıtın sağlanma olasılığının negatif logaritması kayba eklenir. Örn. `P(r_ij ≠ none) ⇒ P(c_j = CLAIM)` ihlali cezalandırılır.
- **Mantık kurallarından damıtma** (Hu vd. 2016, *Harnessing DNNs with Logic Rules*): Kurallarla düzeltilmiş "öğretmen" dağılımı (posterior regularization) → sinir ağı "öğrenci" bunu taklit eder. Az veride özellikle etkili.
- **T-norm / Logic Tensor Networks** (Badreddine vd. 2022): Birinci-derece mantık formüllerini bulanık mantıkla türevlenebilir hale getirir.

Önerilen kural seti (yumuşak ağırlıklı):
```
R1  rel(x,y) ≠ none            → comp(y) = CLAIM                        [sert]
R2  rel(x,y) ≠ none            → comp(x) ∈ {CLAIM, EVIDENCE}            [sert]
R3  conn(x) ∈ {Concession, Contrast} ∧ rel(x,y) ≠ none → rel(x,y)=ATTACK [w≈0.7]
R4  conn(x) ∈ {Cause, Reason}  ∧ rel(x,y) ≠ none → rel(x,y)=SUPPORT     [w≈0.7]
R5  antonym(x,y) (KeNet) ∧ aynı konu → ATTACK eğilimi                   [w≈0.4]
R6  support(a,b) ∧ attack(b,c) → stance(a,c) = against   (tutarlılık)   [w≈0.5]
R7  evidenceType(x)=ExpertOpinion → comp(x)=EVIDENCE                    [w≈0.6]
```
> R3/R4 *yumuşak* tutulmalı; aksi halde model mevcut verideki "ilk kelime" kısayolunu kurala dönüştürür. Bağlaç-silme artırımı (Faz 1d) ile birlikte kullanın.

#### (D) Olasılıksal mantık programlama
- **PSL — Probabilistic Soft Logic:** Jo vd. (TACL 2021) argümantatif ilişki sınıflamasında olgusal tutarlılık, duygu uyumu, nedensel ve normatif ilişki mekanizmalarını mantık kurallarıyla PSL'de birleştirmiştir — projenizin destek/çürütme görevine **doğrudan analog**, Türkçe uyarlaması özgün katkı olur.
- **DeepProbLog** (Manhaeve vd. 2018) ve **Scallop** (Li vd. 2023, türevlenebilir Datalog, PyTorch entegrasyonu): Sinir ağı olasılıklarını mantık programına "nöral yüklem" olarak verip uçtan-uca eğitim. Galassi vd. argüman madenciliğinde bu tür sistemlerin (DeepProbLog, LTN, Markov Mantık Ağları) kullanılmasını savunur.

#### (E) Formal argümantasyon ile akıl yürütme — çıktıdan *anlam* üretmek
- **Dung soyut argümantasyon çerçevesi (1995)** ve **bipolar çerçeveler** (Cayrol & Lagasquie-Schiex 2005): destek + saldırı ilişkileri.
- **QBAF + kademeli (gradual) semantik** — ör. **DF-QuAD** (Rago vd. 2016): Her argümana başlangıç gücü (model güveni / kanıt kalitesi) verilir, destek ve saldırılar üzerinden nihai güç hesaplanır.
- **ArgLLMs** (Freedman vd., AAAI 2025): LLM çıktılarıyla QBAF kurup kademeli semantikle deterministik karar → açıklanabilir ve itiraz edilebilir iddia doğrulama; iddia doğrulamada rekabetçi sonuçlar.
- **ARGUS** (AAAI 2026): LLM tabanlı uçtan-uca argüman madenciliğini, argümantasyon çerçevesi kurma ve sembolik çözücülerle (uzantı hesaplama) birleştiren araç.
- **NARS** (ChangeMyView ikna ediciliği): nöral bileşen bipolar yapı çıkarır, sembolik bileşen kademeli semantikle gücü yayar.

**Projeye uygulama:** Modelin ürettiği graf → QBAF → her iddia için **"argüman gücü"** skoru. Chrome eklentisinde: *"Bu iddia 2 destek, 3 çürütme alıyor; nihai güç 0.31 — zayıf desteklenmiş."* Bu, öneri formundaki dezenformasyon/teyit motivasyonunun somut çıktısıdır.

Minimal DF-QuAD (bağımlılıksız):
```python
def df_quad(base, supporters, attackers, iters=50):
    """base: {arg: τ∈[0,1]}, supporters/attackers: {arg: [arg,...]} (döngüsüz graf için tek geçiş yeterli)."""
    s = dict(base)
    agg = lambda vals: 1 - __import__("math").prod(1 - v for v in vals)  # olasılıksal OR
    for _ in range(iters):
        new = {}
        for a, t in base.items():
            va, vs = agg([s[b] for b in attackers.get(a, [])]), agg([s[b] for b in supporters.get(a, [])])
            new[a] = t - t * (va - vs) if va >= vs else t + (1 - t) * (vs - va)
        s = new
    return s
```

#### (F) LLM + sembolik doğrulayıcı döngüsü
1. LLM paragraftan JSON graf çıkarır.
2. SHACL/ILP denetleyici ihlalleri bulur (ör. "e3 bir *Other*'ı hedefliyor").
3. İhlaller LLM'e geri verilir → onarım (en fazla 2 tur).
4. Ek: Walton şemasına göre **örtük gerekçe (enthymeme/warrant) yeniden kurma** ve kritik soru üretimi (CMNA'25 tarzı şema-güdümlü LLM çalışmaları).

#### (G) Bilgi grafı destekli ilişki tespiti
- Varlık bağlama (Wikidata) + KeNet zıtlıkları + nedensellik ilişkileri (ConceptNet) → "olgusal tutarlılık" ve "nedensel ilişki" öznitelikleri (Jo vd. 2021 mekanizmalarının Türkçe karşılığı).
- Maliyetli; Faz 3'ün sonunda, (B)–(E) tamamlandıktan sonra.

### 4.4 Önerilen hibrit mimari

```
                   ┌─────────────────────── TürkArg Ontolojisi (OWL/SHACL) ───────────────────────┐
                   │  bağlaç sözlüğü · kiplik · kanıt tipleri · Walton şemaları · AIF eşlemesi     │
                   └──────┬──────────────────────┬─────────────────────────┬────────────────────────┘
                          │ (A) öznitelik        │ (C) kurallar → kayıp      │ (B,F) kısıtlar
 Ham Türkçe metin         ▼                      ▼                           ▼
 ──────────────► [Encoder: TabiBERT/ModernBERT-TR/BERTurk]──► BIO+Bileşen+Biaffine İlişki ──► ILP ortak çıkarım
                          ▲                                                    │
                 (2d) LLM öğretmen / ön-etiket                                 ▼
                                                              Geçerli argüman grafı (JSON + AIF/RDF)
                                                                               │
                                                         (E) QBAF / DF-QuAD ───┴──► iddia gücü, açıklama,
                                                                                    kritik sorular (UI/eklenti)
```

### 4.5 Önceliklendirme

| Bileşen | Beklenen performans etkisi | Efor | Özgünlük | Öncelik |
|---|---|---|---|---|
| (B) ILP kısıtlı çıkarım | Yüksek (uçtan-uca) | Düşük | Orta | **1** |
| (A) Bağlaç/kiplik öznitelikleri + TDB sözlüğü | Orta | Düşük | **Yüksek** (Türkçe ekler) | **2** |
| (E) QBAF argüman gücü | Doğrudan F1 değil; uygulama değeri çok yüksek | Düşük | Orta | **3** |
| AIF/OWL ontoloji + SHACL + dışa aktarım | Dolaylı | Orta | **Yüksek** | **4** |
| (C) Semantik kayıp / kural damıtma | Orta–Yüksek (az veride) | Orta | Yüksek | **5** |
| (F) LLM + doğrulayıcı döngüsü | Orta | Orta | Orta | 6 |
| (D) PSL / Scallop ortak eğitim | Orta | Yüksek | Yüksek | 7 |
| (G) KG destekli olgusal tutarlılık | Düşük–Orta | Yüksek | Orta | 8 |

### 4.6 Yayın / katkı açıları
1. **İlk AIF-uyumlu, EDU-düzeyi Türkçe argüman derlemi** + etiketleme kılavuzu.
2. **Türkçe ek-tabanlı söylem bağlaçlarının sembolik öncül olarak kullanımı** — eklemeli dillere özgü nöro-sembolik argüman madenciliği.
3. **Düşük kaynaklı ayarda kısıt-düzenlemeli eğitim** (semantik kayıp / kural damıtma) etkisinin veri boyutuna göre eğrisi (50/100/200/400 paragraf).
4. **LLM vs. encoder vs. nöro-sembolik** karşılaştırması Türkçe için (literatürde yok).
5. Uygulama: QBAF tabanlı açıklanabilir "iddia gücü" göstergesi (teyit/eğitim teknolojisi kullanım senaryosu).

---

## 5. Deney Tasarımı ve Ablasyon Planı

| ID | Konfigürasyon | Soru |
|---|---|---|
| E0 | Baseline'lar (çoğunluk, ilk/en yakın iddia, bağlaç kuralı, TF-IDF+LR) | Alt sınır; H4 |
| E1 | Mevcut sistem, sızıntısız split + OOD test | Gerçek başlangıç noktası |
| E2 | E1 + cased encoder taraması (BERTurk, TabiBERT, ModernBERT-TR, XLM-R-L) | En iyi encoder |
| E3 | E2 + paragraf bağlamı (işaretçili) | Bağlamın katkısı |
| E4 | E3 + ortak çok-görevli + biaffine | Joint vs. pipeline |
| E5 | E4 + NLI-TR ara-görev + MT İngilizce AM | Aktarımın katkısı |
| E6 | E5 + LLM gümüş veri / sentetik (karşı-olgusal) | Veri artırımının katkısı |
| E7 | E6 + (A) öznitelikler | Sembolik girdi |
| E8 | E7 + (B) ILP | Kısıtlı çıkarım |
| E9 | E8 + (C) semantik kayıp | Kısıtla eğitim |
| L1 | İnce-ayarlı LLM (QLoRA, JSON) ± (F) doğrulayıcı | LLM kolu |
| L2 | LLM → encoder damıtma | Hız/başarı ödünleşimi |

Her satır: 5-fold × 3 seed, ortalama ± std, E(n) vs E(n−1) eşleştirilmiş anlamlılık testi. Ek olarak **öğrenme eğrisi** (eğitim verisinin %25/50/75/100'ü) — nöro-sembolik katkının az veride arttığını göstermek için.

---

## 6. Takvim (öneri, ~6 ay)

| Ay | İş | Çıktı / kilometre taşı |
|---|---|---|
| 1 | Faz 0 tamam; 50 paragraflık OOD test; kılavuz v1; Label Studio kurulumu | Dürüst baseline raporu |
| 1–3 | Faz 1a–1b: gerçek veri (LLM ön-etiket + insan düzeltme), haftalık IAA | 200 → 400 paragraf; κ raporu |
| 2 | Faz 1c: MT İngilizce AM + NLI-TR ara-görev; Faz 2a encoder taraması | E2, E5 |
| 3 | Faz 2b–2c: bağlamsal ortak model + biaffine | E3, E4 |
| 3–4 | Faz 2d: LLM kolu, damıtma | L1, L2 |
| 4 | Faz 3: ILP, bağlaç sözlüğü (TDB), QBAF | E7, E8, iddia gücü demo |
| 5 | Faz 3: TAO ontolojisi + SHACL + AIF dışa aktarım; semantik kayıp | E9; AIF veri sürümü |
| 6 | Ablasyon, istatistik, yazım; HF Hub yayını; Chrome eklentisi güncellemesi | Makale taslağı, açık veri/model |

---

## 7. Riskler ve Önlemler

| Risk | Önlem |
|---|---|
| Gerçek veri yavaş birikir | LLM ön-etiket + aktif öğrenme; tek etiketleme + örneklem IAA (öneri formundaki κ ≥ 0.90 kuralı) |
| Düşük IAA (özellikle çürütme) | Pilot sonrası kılavuz revizyonu; "belirsiz → Diğer" kuralı; ilişki tipini iki adımda etiketleme (bağlantı var mı? → tip) |
| Sentetik/MT veride dağılım kayması | Sentetik yalnız eğitimde; ablasyonla katkı ölçümü; altın veriyle son ince ayar |
| Kurallar kısayolu pekiştirir | Kuralları yumuşak tut; bağlaç-silme artırımı; örtük-ilişki alt kümesinde ayrı skor raporla |
| GPU kısıtı (Colab) | Base modeller + LoRA; 4-bit QLoRA; damıtılmış küçük model |
| LLM çıktı geçersizliği | JSON-şemalı kısıtlı çözümleme + SHACL doğrulayıcı |

---

## 8. Hemen Yapılabilecek İlk 10 Adım

1. `data_utils.py`: metin tekilleştirme + `GroupKFold` (konu + şablon kümesi).
2. `data_utils.py`: tüm aday çiftler (K→İ, İ→İ, `k_back=2, k_fwd=1`) ve gerçek `none` sınıfı.
3. 30–50 gerçek paragrafı elle etiketleyip `data/gold_test/` olarak dondur.
4. `baselines.py`: çoğunluk, ilk/en yakın iddia, bağlaç kuralı, TF-IDF+LR.
5. `train_*`: sınıf ağırlıklı kayıp, 5 seed, cased modeller, `evaluate` yerine scikit-learn metrikleri.
6. Uçtan-uca değerlendirme betiği (span eşleşmeli).
7. Türkçe bağlaç sözlüğü (TDB 1.2 envanterinden) → JSON; özel token olarak girdiye ekle.
8. `predict.py`: batch'li ilişki çıkarımı + ILP son-işleme (`PuLP`).
9. NLI-TR ile ilişki modeline ara-görev ısınması.
10. LLM ile sıfır-örnekli baseline + gümüş etiket üretimi (insan düzeltmesi için).

---

## Kaynakça

**Argüman madenciliği — model ve SOTA**
- Stab, C. & Gurevych, I. (2017). Parsing Argumentation Structures in Persuasive Essays. *Computational Linguistics*, 43(3). (ILP ortak çıkarım)
- Persing, I. & Ng, V. (2016). End-to-End Argumentation Mining in Student Essays. *NAACL*.
- Niculae, V., Park, J. & Cardie, C. (2017). Argument Mining with Structured SVMs and RNNs. *ACL*.
- Eger, S., Daxenberger, J. & Gurevych, I. (2017). Neural End-to-End Learning for Computational Argumentation Mining. *ACL*.
- Ye, Y. & Teufel, S. (2021). [End-to-End Argument Mining as Biaffine Dependency Parsing](https://aclanthology.org/2021.eacl-main.55). *EACL*.
- Morio, G. vd. (2022). End-to-end Argument Mining with Cross-corpora Multi-task Learning. *TACL*. ([pdf](https://preview.aclanthology.org/fix_video/2022.tacl-1.37.pdf))
- Cabessa, J., Hernault, H. & Mushtaq, U. (2025). [Argument Mining with Fine-Tuned Large Language Models](https://aclanthology.org/2025.coling-main.442). *COLING*.
- [End-to-End Argument Mining through Autoregressive Argumentative Structure Prediction](https://arxiv.org/abs/2510.16363) (2025).
- [ARGUS: Towards End-to-End Argument Mining with Large Language Models](https://ojs.aaai.org/index.php/AAAI/article/view/42335). *AAAI 2026*.
- [LLM'lerin tek-geçişli uçtan-uca AM'deki sınırları](https://arxiv.org/html/2605.13793) (2026); [Pipeline vs. MTL, öğrenci kompozisyonları](https://ceur-ws.org/Vol-4166/paper4.pdf); [Küçük açık LLM'lerle çok-aşamalı AM](https://arxiv.org/html/2603.03095v1); [Shi & Cocarascu, End to End Argument Mining](https://kclpure.kcl.ac.uk/ws/files/386341049/End_to_End_Argument_Mining.pdf).
- Rinott, R. vd. (2015). Show Me Your Evidence – an Automatic Method for Context Dependent Evidence Detection. *EMNLP*.

**Türkçe kaynaklar**
- [TabiBERT: A Large-Scale ModernBERT Foundation Model and A Unified Benchmark for Turkish](https://arxiv.org/abs/2512.23065) (2025).
- [YTU COSMOS ModernBERT-TR](https://cosmos-ytu.github.io/modernbert-tr-1k/); [MoganBert-TR](https://arxiv.org/pdf/2608.25768).
- Schweter, S. (2020). BERTurk. `dbmdz/bert-base-turkish-cased`.
- Zeyrek, D. & Er, M. [A description of Turkish Discourse Bank 1.2 and an examination of common dependencies in Turkish discourse](https://arxiv.org/abs/2207.05008).
- Budur, E. vd. (2020). Data and Representation for Turkish Natural Language Inference (NLI-TR). *EMNLP*.
- Kartal, Y. S. & Kutlu, M. (2020). TrClaim-19.
- [Multilingual UKP Sentential Argument Mining Corpus (Türkçe MT dahil)](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2502).
- Türkçe LLM değerlendirme: [Cetvel (EACL 2026)](https://aclanthology.org/2026.eacl-long.46), [TurkBench](https://arxiv.org/html/2601.07020v2), [TurkishMMLU](https://arxiv.org/html/2407.12402v2), [TR-MMLU](https://arxiv.org/html/2501.00593v2).

**Ontoloji ve argümantasyon kuramı**
- Rahwan, I., Banihashemi, B., Reed, C., Walton, D. & Abdallah, S. (2011). [Representing and classifying arguments on the Semantic Web](https://www.arg-tech.org/people/chris/publications/2010/ker.pdf). *Knowledge Engineering Review*.
- Chesñevar, C. vd. (2006). Towards an Argument Interchange Format. *KER*.
- Bex, F., Modgil, S., Prakken, H. & Reed, C. [On logical specifications of the Argument Interchange Format](https://webspace.science.uu.nl/~prakk101/pubs/aifsem12.pdf).
- Walton, D., Reed, C. & Macagno, F. (2008). *Argumentation Schemes*. Cambridge UP.
- Toulmin, S. (1958). *The Uses of Argument*.
- Mann, W. & Thompson, S. (1988). Rhetorical Structure Theory.

**Nöro-sembolik YZ ve formal argümantasyon**
- Galassi, A., Kersting, K., Lippi, M., Shao, X. & Torroni, P. [Neural-Symbolic Argumentation Mining: An Argument in Favor of Deep Learning and Reasoning](https://arxiv.org/abs/1905.09103). *Frontiers in Big Data*.
- Jo, Y. vd. (2021). [Classifying Argumentative Relations Using Logical Mechanisms and Argumentation Schemes](https://arxiv.org/abs/2105.07571). *TACL*. (PSL)
- Xu, J. vd. (2018). A Semantic Loss Function for Deep Learning with Symbolic Knowledge. *ICML*.
- Hu, Z. vd. (2016). Harnessing Deep Neural Networks with Logic Rules. *ACL*.
- Manhaeve, R. vd. (2018). DeepProbLog. *NeurIPS*. · Li, Z. vd. (2023). Scallop. *PLDI*. · Badreddine, S. vd. (2022). Logic Tensor Networks. *AIJ*.
- Dung, P. M. (1995). On the acceptability of arguments… *AIJ*. · Cayrol, C. & Lagasquie-Schiex, M.-C. (2005). Bipolar argumentation frameworks.
- Rago, A., Toni, F. vd. (2016). Discontinuity-Free Decision Support with Quantitative Argumentation Debates (DF-QuAD). *KR*.
- Freedman, G. vd. [Argumentative Large Language Models for Explainable and Contestable Decision-Making](https://arxiv.org/abs/2405.02079). *AAAI 2025*; [ArgLLM-App](https://arxiv.org/abs/2602.24172); [ArgEval](https://arxiv.org/abs/2603.14643).
- [NARS: Neuro-symbolic Argumentation Reasoning for persuasiveness (ChangeMyView)](https://arxiv.org/pdf/2610.15091).
- [Argument identification for neurosymbolic dispute resolution in scientific peer review](https://pureportal.spbu.ru/en/publications/argument-identification-for-neurosymbolic-dispute-resolution-in-scientific-peer-review(29f4f5c8-726c-4881-8232-c4f8f3c52ac8).html) (JCDL 2024).
- [Argument-Aware Semantic Alignment of Normative Texts: A Toulmin-Based Neuro-Symbolic Approach](https://arxiv.org/pdf/2608.29529).

> Not: 2026 tarihli bazı ön baskıların (arXiv) yayın mekânları teyit edilmelidir; atıf yapmadan önce son sürümü kontrol edin. Tabloda verilen kural ağırlıkları ve `relationPrior` değerleri örnek amaçlıdır, veriden öğrenilmelidir.
