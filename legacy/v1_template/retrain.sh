#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
#  retrain.sh — Türkçe Argüman Madenciliği Yeniden Eğitim Scripti
# ═══════════════════════════════════════════════════════════════════
#
# KULLANIM:
#   1. Yeni veri dosyanızı (JSON formatında) data/raw/ klasörüne koyun
#   2. Terminal'de bu komutu çalıştırın:
#        bash retrain.sh
#
# SEÇENEKLER:
#   bash retrain.sh modernbert    → Sadece ModernBERT'i yeniden eğit
#   bash retrain.sh roberta       → Sadece RoBERTa'yı yeniden eğit
#   bash retrain.sh all           → Her ikisini de yeniden eğit (varsayılan)
#
# ═══════════════════════════════════════════════════════════════════

set -e  # Herhangi bir hata olursa dur

# ── Renk kodları (terminal çıktısı için) ──
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'  # Renk sıfırla

echo ""
echo -e "${BLUE}╔════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   🇹🇷  Türkçe Argüman Madenciliği              ║${NC}"
echo -e "${BLUE}║       Yeniden Eğitim Başlatılıyor...           ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════╝${NC}"
echo ""

# ── Hangi model(ler) eğitilsin? ──
MODEL="${1:-all}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# ── Klasör kontrolü ──
if [ ! -d "data/raw" ]; then
    echo -e "${RED}❌ 'data/raw/' klasörü bulunamadı!${NC}"
    echo "   Bu scripti proje ana dizininde çalıştırın."
    exit 1
fi

JSON_COUNT=$(ls data/raw/*.json 2>/dev/null | wc -l)
if [ "$JSON_COUNT" -eq 0 ]; then
    echo -e "${RED}❌ 'data/raw/' klasöründe hiç .json dosyası yok!${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Veri dosyaları bulundu: ${JSON_COUNT} adet JSON${NC}"
echo ""

# ── Python ortamı kontrolü ──
if ! command -v python &> /dev/null && ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python bulunamadı! Lütfen Python 3.8+ kurun.${NC}"
    exit 1
fi

PYTHON="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON="python"
fi

# ── Adım 1: Veri Hazırlama ──
echo -e "${YELLOW}━━━ ADIM 1/4: Veri hazırlanıyor... ━━━${NC}"
# data/synthetic/ varsa (src/synth/pipeline.py çıktısı) YALNIZCA eğitim setine eklenir
if [ -d "data/synthetic" ]; then
    echo -e "  Sentetik veri bulundu → yalnızca eğitim setine eklenecek"
    $PYTHON src/data_utils.py data/raw data/processed data/synthetic
else
    $PYTHON src/data_utils.py data/raw data/processed
fi
echo -e "${GREEN}✓ Veri hazırlama tamamlandı${NC}"
echo ""

# ── Yardımcı fonksiyon: tek model eğitimi ──
train_model() {
    local model_key=$1
    echo -e "${YELLOW}━━━ MODEL: ${model_key} ━━━${NC}"
    echo ""

    # Önceki modeli yedekle (varsa)
    if [ -d "models/${model_key}" ]; then
        BACKUP_DIR="models/${model_key}_backup_${TIMESTAMP}"
        echo -e "  Önceki model yedekleniyor → ${BACKUP_DIR}"
        mv "models/${model_key}" "${BACKUP_DIR}"
    fi
    mkdir -p "models/${model_key}/component" "models/${model_key}/relation"

    # Component eğitimi
    echo -e "${YELLOW}  → Bileşen sınıflandırıcısı eğitiliyor (Claim/Evidence/Other)...${NC}"
    $PYTHON src/train_component.py \
        --model "$model_key" \
        --data-dir data/processed \
        --raw-dir data/raw \
        --output-dir "models/${model_key}/component"
    echo -e "${GREEN}  ✓ Component eğitimi tamamlandı${NC}"
    echo ""

    # Relation eğitimi
    echo -e "${YELLOW}  → İlişki sınıflandırıcısı eğitiliyor (Support/Attack/None)...${NC}"
    $PYTHON src/train_relation.py \
        --model "$model_key" \
        --data-dir data/processed \
        --raw-dir data/raw \
        --output-dir "models/${model_key}/relation"
    echo -e "${GREEN}  ✓ Relation eğitimi tamamlandı${NC}"
    echo ""
}

# ── Adım 2: Model Eğitimi ──
echo -e "${YELLOW}━━━ ADIM 2/4: Model(ler) eğitiliyor... ━━━${NC}"
echo ""

if [ "$MODEL" = "modernbert" ] || [ "$MODEL" = "all" ]; then
    train_model "modernbert"
fi

if [ "$MODEL" = "roberta" ] || [ "$MODEL" = "all" ]; then
    train_model "roberta"
fi

# ── Adım 3: Değerlendirme ──
echo -e "${YELLOW}━━━ ADIM 3/4: Modeller değerlendiriliyor... ━━━${NC}"
$PYTHON src/evaluation.py --data-dir data/processed --model-dir models --out-dir results
echo -e "${GREEN}✓ Değerlendirme tamamlandı${NC}"
echo ""

# ── Adım 4: Sonuçları Arşivle ──
echo -e "${YELLOW}━━━ ADIM 4/4: Sonuçlar arşivleniyor... ━━━${NC}"
ARCHIVE_DIR="results/archive/${TIMESTAMP}"
mkdir -p "$ARCHIVE_DIR"
cp results/*.json "$ARCHIVE_DIR/" 2>/dev/null || true
cp results/*.png  "$ARCHIVE_DIR/" 2>/dev/null || true
cp results/comparison_report.html "$ARCHIVE_DIR/" 2>/dev/null || true
echo -e "${GREEN}✓ Sonuçlar arşivlendi: ${ARCHIVE_DIR}${NC}"
echo ""

# ── Özet ──
echo -e "${BLUE}╔════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   ✅ Yeniden Eğitim Tamamlandı!               ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════╝${NC}"
echo ""
echo "  📊 Karşılaştırma raporunu açmak için:"
echo -e "     ${GREEN}open results/comparison_report.html${NC}  (Mac)"
echo -e "     ${GREEN}xdg-open results/comparison_report.html${NC}  (Linux)"
echo ""
echo "  📁 Arşivlenen sonuçlar: ${ARCHIVE_DIR}"
echo ""
