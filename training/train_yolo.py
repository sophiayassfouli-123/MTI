"""Fine-tuning de YOLOv8 sur des vues de vidéosurveillance (livrable n° 2).

Jeu principal : NewLuggageDataset (github.com/CostiCatargiu/NewLuggageDataset),
12 000+ images annotées en plongée. Enrichissement possible avec les jeux
Kaggle « Suitcase / Luggage » et « Handbag » (DataCluster Labs).

Préparation attendue (format YOLO) :
    datasets/luggage/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt      # "cls cx cy w h" normalisés

Utilisez ``prepare_dataset.py`` pour fusionner plusieurs sources et
uniformiser les classes en {0: person, 1: backpack, 2: handbag, 3: suitcase}.

Sur Kaggle / Colab (GPU) :
    pip install ultralytics
    python training/train_yolo.py --data training/luggage.yaml --model yolov8s.pt --epochs 80

Le meilleur modèle est copié dans models/yolov8_luggage.pt, utilisé
automatiquement par le pipeline.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "training" / "luggage.yaml"))
    ap.add_argument("--model", default="yolov8s.pt", help="point de départ COCO (n/s/m)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960, help="haute résolution : petits sacs vus de loin")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="")
    ap.add_argument("--name", default="yolov8_luggage")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        name=args.name,
        patience=20,
        cos_lr=True,
        close_mosaic=10,
        # augmentations adaptées à la vidéosurveillance : éclairage, échelle, flou
        hsv_v=0.5, hsv_s=0.6, degrees=3.0, scale=0.6, translate=0.1,
        fliplr=0.5, mosaic=1.0, mixup=0.1, copy_paste=0.1,
        plots=True,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz, split="test" if _has_test(args.data) else "val")
    print(f"mAP@50 = {metrics.box.map50:.3f}   mAP@50-95 = {metrics.box.map:.3f}")
    for i, name in model.names.items():
        try:
            print(f"   {name:10s} AP50 = {metrics.box.ap50[i]:.3f}")
        except (IndexError, AttributeError):
            pass

    best = Path(model.trainer.best)
    dest = ROOT / "models" / "yolov8_luggage.pt"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy(best, dest)
    print(f"Modèle fine-tuné copié vers {dest}")


def _has_test(data_yaml: str) -> bool:
    import yaml
    with open(data_yaml, encoding="utf-8") as fh:
        return bool(yaml.safe_load(fh).get("test"))


if __name__ == "__main__":
    main()
