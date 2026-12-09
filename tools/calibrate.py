"""Calibration de l'homographie image → sol (distance métrique exacte).

1. Une image de la vidéo s'affiche : cliquez au moins 4 repères AU SOL dont vous
   connaissez la position réelle (coins de dalles, marquages, pieds de piliers).
2. Pour chaque clic, saisissez dans la console ses coordonnées en mètres « X Y ».
3. La matrice est écrite dans config.yaml (geometry.homography).

    python tools/calibrate.py --source data/PETS2006/S1-T1-C/video/pets2006/S1-T1-C/3
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# console Windows : forcer l'UTF-8 (accents, flèches)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, save_config  # noqa: E402
from src.pipeline import open_source  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cap, _ = open_source(args.source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Lecture impossible")
    # même redimensionnement que le pipeline : l'homographie s'applique à l'image de travail
    img = Preprocessor(cfg.preprocessing, cfg.video.process_width).resize(frame)
    pts_img, pts_world = [], []
    view = img.copy()

    def on_click(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(view, str(len(pts_img) + 1), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("calibration", view)
        cv2.waitKey(1)
        raw = input(f"Point {len(pts_img) + 1} ({x}, {y}) → coordonnées sol en mètres « X Y » : ")
        X, Y = map(float, raw.replace(",", " ").split()[:2])
        pts_img.append((x, y))
        pts_world.append((X, Y))

    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_click)
    print("Cliquez ≥ 4 points au sol, puis appuyez sur [Entrée] dans la fenêtre (Échap = annuler).")
    cv2.imshow("calibration", view)
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == 27:
            sys.exit("Annulé")
        if k in (13, 10) and len(pts_img) >= 4:
            break
    cv2.destroyAllWindows()

    Hm, mask = cv2.findHomography(np.float32(pts_img), np.float32(pts_world), cv2.RANSAC, 0.3)
    proj = cv2.perspectiveTransform(np.float32(pts_img)[None], Hm)[0]
    err = np.linalg.norm(proj - np.float32(pts_world), axis=1)
    print(f"Erreur de reprojection : moyenne {err.mean():.3f} m, max {err.max():.3f} m")
    # remplacement ciblé de la ligne « homography: » (préserve les commentaires du YAML)
    text = Path(args.config).read_text(encoding="utf-8")
    flat = "[" + ", ".join("[" + ", ".join(f"{v:.8g}" for v in row) + "]" for row in Hm.tolist()) + "]"
    new_text, n = re.subn(r"(?m)^(\s*homography:\s*)[^#\n]*", lambda m: m.group(1) + flat + "  ", text, count=1)
    if n:
        Path(args.config).write_text(new_text, encoding="utf-8")
    else:
        cfg.geometry.homography = Hm.tolist()
        save_config(cfg, args.config)
    print(f"Homographie enregistrée dans {args.config}")


if __name__ == "__main__":
    main()
