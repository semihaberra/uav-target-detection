# =============================================================
#  kamera_test.py — Canlı Kamera ile Hedef Tespiti
#
#  Kameradan gelen görüntüde hedefleri gerçek zamanlı tespit eder,
#  kutuları ve anlık FPS'i ekrana çizer. Hem .pt modeli (laptop)
#  hem de NCNN modeli (Raspberry Pi) ile çalışır.
#
#  Kullanım:
#    Laptop:        python kamera_test.py --model best.pt
#    Raspberry Pi:  python kamera_test.py --model best_ncnn_model
#  Çıkmak için 'q' tuşuna basın.
# =============================================================

import argparse
import time

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Canlı kamera hedef tespiti")
    parser.add_argument("--model", default="best.pt", help=".pt dosyası veya NCNN model klasörü")
    parser.add_argument("--kamera", type=int, default=0, help="Kamera numarası")
    parser.add_argument("--conf", type=float, default=0.6,
                        help="Güven eşiği: bu değerin altındaki tespitler gösterilmez")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="NMS örtüşme eşiği: aynı hedefe ait çakışan kutuları eler")
    args = parser.parse_args()

    model = YOLO(args.model, task="detect")
    cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return

    print("Kamera testi başladı. Çıkmak için 'q' tuşuna basın.")
    fps_ort = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Kameradan görüntü alınamadı!")
            break

        t0 = time.perf_counter()
        results = model.predict(frame, conf=args.conf, iou=args.iou, verbose=False)
        fps = 1.0 / (time.perf_counter() - t0)
        fps_ort = fps if fps_ort == 0 else 0.9 * fps_ort + 0.1 * fps  # yumuşatılmış FPS

        cizili = results[0].plot()
        cv2.putText(cizili, f"FPS: {fps_ort:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("IHA Hedef Tespiti", cizili)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Ortalama FPS: {fps_ort:.1f}")


if __name__ == "__main__":
    main()
