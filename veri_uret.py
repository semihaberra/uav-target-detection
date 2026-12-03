# =============================================================
#  veri_uret.py — Sentetik Eğitim Verisi Üretici
#
#  Gerçek zemin fotoğraflarının (dataset/arkaplanlar/) üzerine
#  renkli geometrik hedefler çizerek YOLO formatında etiketli
#  hibrit bir veri seti oluşturur. Klasör boşsa yapay zemin üretir.
#
#  Kullanım:  python veri_uret.py --train 4000 --val 800 --test 400
# =============================================================

import cv2
import numpy as np
import os
import random
import argparse
import math
import glob

# ─── AYARLAR ─────────────────────────────────────────────────
GORSEL_BOYUT = 640        # px (YOLO standart)
VARSAYILAN_TRAIN = 4000
VARSAYILAN_VAL   = 800
VARSAYILAN_TEST  = 400
NEGATIF_ORAN     = 0.1    # Hiç hedef içermeyen görsel oranı

RENKLER = {
    "mavi":    {"min": (180, 100, 0),   "max": (255, 180, 80)},
    "kirmizi": {"min": (0, 0, 180),     "max": (80, 80, 255)},
}

ZEMIN_RENKLERI = [
    ((34, 120, 50),   (60, 160, 90)),    # çimen yeşili
    ((30, 90, 100),   (50, 130, 150)),   # toprak kahverengi
    ((100, 100, 100), (160, 160, 160)),  # asfalt gri
]

SINIFLAR = {
    0: "mavi_kare", 1: "kirmizi_kare", 2: "mavi_altigen", 3: "kirmizi_ucgen",
}

# ─── GERÇEK ZEMİN YÖNETİMİ ──────────────────────────────────

def sentetik_zemin_uret(boyut: int) -> np.ndarray:
    """Klasörde fotoğraf yoksa eski yapay zemini üretir (Hata önleyici)."""
    zemin_min, zemin_max = random.choice(ZEMIN_RENKLERI)
    zemin = np.zeros((boyut, boyut, 3), dtype=np.uint8)
    for c in range(3):
        zemin[:, :, c] = random.randint(zemin_min[c], zemin_max[c])
    gurultu = np.random.randint(-20, 20, (boyut, boyut, 3), dtype=np.int16)
    zemin = np.clip(zemin.astype(np.int16) + gurultu, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(zemin, (5, 5), 0)

def gercek_zemin_getir(boyut: int, base_dir: str) -> np.ndarray:
    """Arkaplanlar klasöründen rastgele bir resim seçer ve keser."""
    arkaplan_klasoru = os.path.join(base_dir, "arkaplanlar")
    
    # Klasör yoksa oluştur
    if not os.path.exists(arkaplan_klasoru):
        os.makedirs(arkaplan_klasoru)
        return sentetik_zemin_uret(boyut)

    # Klasördeki fotoğrafları bul (.jpg, .jpeg, .png)
    resimler = []
    for uzanti in ("*.jpg", "*.jpeg", "*.png"):
        resimler.extend(glob.glob(os.path.join(arkaplan_klasoru, uzanti)))
    
    # Eğer klasör boşsa sentetik zemin ver
    if not resimler:
        return sentetik_zemin_uret(boyut)

    secilen_yol = random.choice(resimler)
    img = cv2.imread(secilen_yol)

    if img is None:
        return sentetik_zemin_uret(boyut)

    h, w = img.shape[:2]

    # Fotoğraf 640x640'tan küçükse büyüt
    if h < boyut or w < boyut:
        img = cv2.resize(img, (max(boyut, w), max(boyut, h)))
        h, w = img.shape[:2]

    # Rastgele bir 640x640 alan kes
    y_rastgele = random.randint(0, h - boyut)
    x_rastgele = random.randint(0, w - boyut)

    kesilen = img[y_rastgele:y_rastgele+boyut, x_rastgele:x_rastgele+boyut].copy()
    return kesilen

# ─── ŞEKİL ÇİZİMİ ────────────────────────────────────────────

def rastgele_renk(renk_adi: str) -> tuple:
    r = RENKLER[renk_adi]
    return tuple(random.randint(r["min"][c], r["max"][c]) for c in range(3))

def kare_ciz(img, merkez_x, merkez_y, boyut, renk):
    aci = random.uniform(-15, 15)
    kutu = cv2.boxPoints(((merkez_x, merkez_y), (boyut, boyut), aci))
    kutu = np.intp(kutu)
    cv2.fillPoly(img, [kutu], renk)
    return kutu

def altigen_ciz(img, merkez_x, merkez_y, yaricap, renk):
    aci_offset = random.uniform(0, 60)
    noktalar = []
    for i in range(6):
        aci = math.radians(60 * i + aci_offset)
        x = int(merkez_x + yaricap * math.cos(aci))
        y = int(merkez_y + yaricap * math.sin(aci))
        noktalar.append([x, y])
    noktalar = np.array(noktalar, dtype=np.int32)
    cv2.fillPoly(img, [noktalar], renk)
    return noktalar

def ucgen_ciz(img, merkez_x, merkez_y, boyut, renk):
    aci_offset = random.uniform(0, 120)
    noktalar = []
    for i in range(3):
        aci = math.radians(120 * i + aci_offset - 90)
        x = int(merkez_x + boyut * math.cos(aci))
        y = int(merkez_y + boyut * math.sin(aci))
        noktalar.append([x, y])
    noktalar = np.array(noktalar, dtype=np.int32)
    cv2.fillPoly(img, [noktalar], renk)
    return noktalar

def bbox_hesapla(noktalar, img_boyut: int) -> tuple:
    if isinstance(noktalar, np.ndarray):
        x_min, x_max = max(0, noktalar[:, 0].min()), min(img_boyut, noktalar[:, 0].max())
        y_min, y_max = max(0, noktalar[:, 1].min()), min(img_boyut, noktalar[:, 1].max())
    else: return None

    cx, cy = ((x_min + x_max) / 2) / img_boyut, ((y_min + y_max) / 2) / img_boyut
    w, h = (x_max - x_min) / img_boyut, (y_max - y_min) / img_boyut

    if w < 0.02 or h < 0.02 or w > 0.95 or h > 0.95 or cx < 0 or cy < 0 or cx > 1 or cy > 1: return None
    return (cx, cy, w, h)

# ─── AUGMENTATION (EFEKTLER) ─────────────────────────────────

def augmentation_uygula(img: np.ndarray) -> np.ndarray:
    if random.random() > 0.3:
        img = np.clip(img * random.uniform(0.6, 1.4), 0, 255).astype(np.uint8)
    if random.random() > 0.5:
        img = cv2.GaussianBlur(img, (random.choice([3, 5]), random.choice([3, 5])), 0)
    if random.random() > 0.6:
        golge = img.copy()
        x1, y1 = random.randint(0, GORSEL_BOYUT // 2), random.randint(0, GORSEL_BOYUT // 2)
        x2, y2 = random.randint(GORSEL_BOYUT // 2, GORSEL_BOYUT), random.randint(GORSEL_BOYUT // 2, GORSEL_BOYUT)
        golge[y1:y2, x1:x2] = (golge[y1:y2, x1:x2] * 0.6).astype(np.uint8)
        img = golge
    return img

# ─── GÖRSEL ÜRETİMİ ──────────────────────────────────────────

def gorsel_uret(img_id: int, base_dir: str) -> tuple:
    img = gercek_zemin_getir(GORSEL_BOYUT, base_dir)
    etiketler, yerlestirilmis = [], []

    # Görsellerin %10'u negatif örnek: hiç hedef çizilmez, etiket dosyası boş kalır.
    # Bu, modelin hedef olmayan zeminlerde yanlış alarm vermesini azaltır.
    if random.random() < NEGATIF_ORAN:
        return augmentation_uygula(img), etiketler

    for _ in range(random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]):
        sinif_id = random.randint(0, 3)
        boyut = random.randint(40, 180) if sinif_id in [0, 2] else random.randint(25, 120)
        margin = boyut + 10
        merkez_x, merkez_y = random.randint(margin, GORSEL_BOYUT - margin), random.randint(margin, GORSEL_BOYUT - margin)

        cakisiyor = any(abs(merkez_x - px) < (boyut + ps) // 2 + 20 and abs(merkez_y - py) < (boyut + ps) // 2 + 20 for (px, py, ps) in yerlestirilmis)
        if cakisiyor: continue

        yerlestirilmis.append((merkez_x, merkez_y, boyut))

        if sinif_id == 0: noktalar = kare_ciz(img, merkez_x, merkez_y, boyut, rastgele_renk("mavi"))
        elif sinif_id == 1: noktalar = kare_ciz(img, merkez_x, merkez_y, boyut, rastgele_renk("kirmizi"))
        elif sinif_id == 2: noktalar = altigen_ciz(img, merkez_x, merkez_y, boyut // 2, rastgele_renk("mavi"))
        elif sinif_id == 3: noktalar = ucgen_ciz(img, merkez_x, merkez_y, boyut // 2, rastgele_renk("kirmizi"))

        if noktalar is not None:
            bbox = bbox_hesapla(noktalar, GORSEL_BOYUT)
            if bbox:
                etiketler.append(f"{sinif_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")

    return augmentation_uygula(img), etiketler

def veri_seti_uret(split: str, adet: int, base_dir: str):
    img_dir, lbl_dir = os.path.join(base_dir, split, "images"), os.path.join(base_dir, split, "labels")
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)
    print(f"\n[{split.upper()}] {adet} görsel üretiliyor...")

    for i in range(adet):
        img, etiketler = gorsel_uret(i, base_dir)
        cv2.imwrite(os.path.join(img_dir, f"img_{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(lbl_dir, f"img_{i:05d}.txt"), "w") as f: f.write("\n".join(etiketler))
        if (i + 1) % 500 == 0: print(f"  {i + 1}/{adet} tamamlandı")
    print(f"  [{split.upper()}] TAMAMLANDI!")

def main():
    parser = argparse.ArgumentParser(description="Sentetik İHA hedef veri seti üretir (YOLO formatı).")
    parser.add_argument("--train", type=int, default=VARSAYILAN_TRAIN)
    parser.add_argument("--val", type=int, default=VARSAYILAN_VAL)
    parser.add_argument("--test", type=int, default=VARSAYILAN_TEST)
    parser.add_argument("--seed", type=int, default=None, help="Tekrarlanabilir sonuç için rastgelelik tohumu")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

    print("=" * 50 + "\n  SENTETİK VERİ ÜRETİCİ\n" + "=" * 50)
    veri_seti_uret("train", args.train, base)
    veri_seti_uret("val", args.val, base)
    veri_seti_uret("test", args.test, base)

if __name__ == "__main__":
    main()