# =============================================================
#  egit.py — YOLO11 Model Eğitimi
#
#  data.yaml'da tanımlanan veri setiyle YOLO11n modelini eğitir.
#  Sonuçlar runs/detect/<isim>/ klasörüne kaydedilir.
#
#  Kullanım:  python egit.py --epochs 50 --device cpu
#             python egit.py --device 0        (NVIDIA GPU varsa)
#             python egit.py --model runs/detect/sentetik/weights/best.pt \
#                            --data gercek_veri.yaml --name gercek
#             (önceki modelden başlayıp gerçek veriyle ince ayar)
# =============================================================

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO11 eğitim betiği")
    parser.add_argument("--model", default="yolo11n.pt", help="Başlangıç ağırlıkları")
    parser.add_argument("--data", default="data.yaml", help="Veri seti tanım dosyası")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="'cpu' veya GPU numarası (ör. 0)")
    parser.add_argument("--name", default="teknofest_model", help="Kayıt klasörü adı")
    args = parser.parse_args()

    # yolo11n (nano): en küçük ve en hızlı YOLO11 modeli.
    # Raspberry Pi gibi zayıf donanımda gerçek zamanlı çalışabilmesi için seçildi.
    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )

    print(f"\nEğitim tamamlandı. En iyi model: runs/detect/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
