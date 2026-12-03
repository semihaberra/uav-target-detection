# =============================================================
#  devam.py — Yarıda Kalan Eğitime Devam Etme
#
#  Eğitim kesilirse (elektrik, kapanma vb.) son checkpoint'ten
#  (last.pt) aynı epoch ve ayarlarla devam eder.
#
#  Kullanım:  python devam.py --run runs/detect/teknofest_model
# =============================================================

import argparse
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Eğitime kaldığı yerden devam et")
    parser.add_argument("--run", default="runs/detect/teknofest_model",
                        help="Devam edilecek eğitim klasörü")
    args = parser.parse_args()

    model = YOLO(os.path.join(args.run, "weights", "last.pt"))
    model.train(resume=True)


if __name__ == "__main__":
    main()
