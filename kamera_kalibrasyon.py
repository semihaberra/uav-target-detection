# =============================================================
#  kamera_kalibrasyon.py — Satranç Tahtası ile Kamera Kalibrasyonu
#
#  Farklı açılardan çekilmiş satranç tahtası fotoğraflarından
#  kameranın iç matrisini ve lens bozulma katsayılarını hesaplar.
#  Bu değerler, görüntüdeki bozulmayı düzeltmek ve hedefin piksel
#  konumunu gerçek dünya koordinatına doğru çevirmek için gerekir.
#
#  Kullanım:  python kamera_kalibrasyon.py kalibrasyon_fotolari/ --kare-boyutu 25
#  Çıktı:     kalibrasyon.npz (camera_matrix, dist_coeffs)
# =============================================================

import argparse
import glob
import os

import cv2
import numpy as np


def kamera_kalibre_et(klasor, tahta_boyutu=(9, 6), kare_boyutu=1.0):
    """tahta_boyutu: İÇ köşe sayısı (sütun, satır).
    kare_boyutu: Bir karenin gerçek kenar uzunluğu (ör. mm).

    Döndürür: (kamera_matrisi, bozulma_katsayilari, rms_hata) veya (None, None, None)
    """
    sutun, satir = tahta_boyutu
    # Tahtadaki köşelerin gerçek dünyadaki 3B konumları (z = 0 düzlemi)
    objp = np.zeros((sutun * satir, 3), np.float32)
    objp[:, :2] = np.mgrid[0:sutun, 0:satir].T.reshape(-1, 2) * kare_boyutu

    nokta_3b, nokta_2b = [], []
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    resimler = []
    for uzanti in ("*.jpg", "*.jpeg", "*.png"):
        resimler.extend(glob.glob(os.path.join(klasor, uzanti)))

    goruntu_boyutu = None
    for yol in sorted(resimler):
        img = cv2.imread(yol)
        if img is None:
            continue
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        goruntu_boyutu = gri.shape[::-1]

        bulundu, koseler = cv2.findChessboardCorners(gri, tahta_boyutu, None)
        if bulundu:
            # Köşe konumlarını piksel altı hassasiyetle iyileştir
            koseler = cv2.cornerSubPix(gri, koseler, (11, 11), (-1, -1), kriter)
            nokta_3b.append(objp)
            nokta_2b.append(koseler)

    print(f"Satranç tahtası {len(nokta_3b)}/{len(resimler)} görüntüde bulundu")
    if not nokta_3b:
        return None, None, None

    rms, mtx, dist, _, _ = cv2.calibrateCamera(nokta_3b, nokta_2b, goruntu_boyutu, None, None)
    return mtx, dist, rms


def bozulmayi_duzelt(img, mtx, dist):
    """Kalibrasyon sonuçlarıyla görüntüdeki lens bozulmasını giderir."""
    h, w = img.shape[:2]
    yeni_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    duz = cv2.undistort(img, mtx, dist, None, yeni_mtx)
    x, y, rw, rh = roi
    return duz[y:y + rh, x:x + rw] if rw > 0 and rh > 0 else duz


def main():
    parser = argparse.ArgumentParser(description="Satranç tahtası ile kamera kalibrasyonu")
    parser.add_argument("klasor", help="Satranç tahtası fotoğraflarının klasörü")
    parser.add_argument("--sutun", type=int, default=9, help="Yatay iç köşe sayısı")
    parser.add_argument("--satir", type=int, default=6, help="Dikey iç köşe sayısı")
    parser.add_argument("--kare-boyutu", type=float, default=1.0, help="Kare kenarı (ör. mm)")
    parser.add_argument("--cikti", default="kalibrasyon.npz")
    args = parser.parse_args()

    mtx, dist, rms = kamera_kalibre_et(args.klasor, (args.sutun, args.satir), args.kare_boyutu)
    if mtx is None:
        print("Kalibrasyon başarısız: satranç tahtası bulunamadı.")
        return

    print(f"Yeniden izdüşüm hatası (RMS): {rms:.4f} piksel")
    print("Kamera matrisi:\n", mtx)
    print("Bozulma katsayıları:\n", dist.ravel())
    np.savez(args.cikti, camera_matrix=mtx, dist_coeffs=dist)
    print(f"Kaydedildi: {args.cikti}")


if __name__ == "__main__":
    main()
