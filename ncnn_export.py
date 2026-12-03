# =============================================================
#  ncnn_export.py — Modeli Raspberry Pi için NCNN'e Çevirme
#
#  PyTorch modeli (.pt) Raspberry Pi'nin ARM işlemcisinde yavaş
#  çalışır. NCNN, mobil/gömülü cihazlar için optimize edilmiş bir
#  çıkarım kütüphanesidir ve CPU'da belirgin şekilde daha hızlıdır.
#
#  Çıktı: <model_adı>_ncnn_model/ klasörü
#         (model.ncnn.param, model.ncnn.bin, metadata.yaml)
#
#  Kullanım:  python ncnn_export.py --model runs/detect/teknofest_model/weights/best.pt
# =============================================================

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO modelini NCNN formatına çevir")
    parser.add_argument("--model", required=True, help="Eğitilmiş .pt dosyası")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.model)
    yol = model.export(format="ncnn", imgsz=args.imgsz)
    print(f"NCNN modeli kaydedildi: {yol}")


if __name__ == "__main__":
    main()
