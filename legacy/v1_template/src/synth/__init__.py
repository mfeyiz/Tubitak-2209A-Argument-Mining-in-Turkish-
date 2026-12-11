"""
synth — Türkçe argüman madenciliği için LLM tabanlı sentetik veri üretim hattı.

Aşamalar:
  1. skeleton  : Argüman grafı iskeleti örnekle (bileşen sayıları, ilişkiler, sıra, bağlaç, kanıt tipi)
  2. prompts   : İskeleti Türkçe üretim istemine çevir
  3. llm       : LLM arka ucu (anthropic | openai_compat | mock)
  4. validate  : Yapısal + dilsel + sembolik kısıt denetimi, kısayol (ilk kelime) kotası
  5. dedup     : Karakter n-gram tabanlı yakın-kopya filtresi (gerçek veriye ve birbirine karşı)
  6. judge     : (opsiyonel) Kör yeniden etiketleme ile tutarlılık doğrulaması
  7. augment   : Bağlaç silme + karşı-olgusal minimal çift üretimi
  8. pipeline  : CLI, devam ettirilebilir üretim, manifest ve istatistik raporu

Kullanım:
  python -m src.synth.pipeline --backend mock --n 20 --out data/synthetic/deneme
"""
