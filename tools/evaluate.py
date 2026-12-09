"""Protocole d'évaluation (cahier des charges §8).

1. **Tests événementiels** : VP / FN / FP sur les alertes d'abandon et erreur
   temporelle entre l'instant attendu et l'instant de l'alerte.
2. **Qualité du suivi** : MOTA et IDF1 (via ``motmetrics`` si installé, sinon
   MOTA calculé en interne) quand la vérité terrain par image est disponible.
3. **Fluidité** : FPS moyen du pipeline complet.

Vérité terrain attendue (JSON, à côté de la vidéo ou via --gt) :
    {"expected_alerts": [{"kind": "ABANDON", "t": 38.5}, ...],
     "frames": {"0": [{"bbox": [x1,y1,x2,y2], "cls": "person", "id": "A"}], ...}}   # optionnel

Pour PETS 2006 / ABODA, renseignez ``expected_alerts`` à partir des
annotations officielles (instant d'alarme de chaque séquence).

    python tools/evaluate.py --source data/videos_test/demo_synthetique.mp4 --detector mock
    python tools/evaluate.py --source data/ABODA/video3.avi --gt data/ABODA/video3_gt.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

# console Windows : forcer l'UTF-8 (accents, flèches)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.pipeline import AbandonedLuggagePipeline, open_source  # noqa: E402
from src.structures import iou  # noqa: E402


def match_events(expected, predicted, kind, tol_before, tol_after):
    exp = [e for e in expected if e["kind"] == kind]
    pred = [p for p in predicted if p.kind == kind]
    used = set()
    tp, errors = 0, []
    for e in exp:
        best, best_dt = None, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            dt = p.t - e["t"]
            if -tol_before <= dt <= tol_after and (best_dt is None or abs(dt) < abs(best_dt)):
                best, best_dt = j, dt
        if best is not None:
            used.add(best)
            tp += 1
            errors.append(best_dt)
    fn = len(exp) - tp
    fp = len(pred) - len(used)
    return tp, fn, fp, errors


class TrackingEval:
    """MOTA (+ IDF1 si motmetrics est disponible), classe par classe confondue."""

    def __init__(self):
        try:
            import motmetrics as mm
            self.mm = mm
            self.acc = mm.MOTAccumulator(auto_id=True)
        except ImportError:
            self.mm = None
        self.gt_total = self.fp = self.fn = self.idsw = 0
        self.last_match: dict = {}

    def update(self, gt_objs, tracks, scale):
        gt_boxes = [np.array(g["bbox"]) * scale for g in gt_objs]
        gt_ids = [f'{g["cls"]}:{g.get("id")}' for g in gt_objs]
        tr_boxes = [t.bbox for t in tracks]
        tr_ids = [t.track_id for t in tracks]
        if self.mm is not None:
            dist = [[1 - iou(g, t) if iou(g, t) >= 0.5 else np.nan for t in tr_boxes] for g in gt_boxes]
            self.acc.update(gt_ids, tr_ids, dist)
        self.gt_total += len(gt_boxes)
        if gt_boxes and tr_boxes:
            cost = np.array([[1 - iou(g, t) for t in tr_boxes] for g in gt_boxes])
            rows, cols = linear_sum_assignment(cost)
            pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= 0.5]
        else:
            pairs = []
        self.fn += len(gt_boxes) - len(pairs)
        self.fp += len(tr_boxes) - len(pairs)
        for r, c in pairs:
            g = gt_ids[r]
            if g in self.last_match and self.last_match[g] != tr_ids[c]:
                self.idsw += 1
            self.last_match[g] = tr_ids[c]

    def summary(self):
        out = {"MOTA": 1 - (self.fn + self.fp + self.idsw) / max(1, self.gt_total),
               "FN": self.fn, "FP": self.fp, "IDSW": self.idsw}
        if self.mm is not None:
            mh = self.mm.metrics.create()
            s = mh.compute(self.acc, metrics=["mota", "idf1"], name="all")
            out["MOTA"] = float(s["mota"].iloc[0])
            out["IDF1"] = float(s["idf1"].iloc[0])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--gt", help="JSON de vérité terrain (défaut : <vidéo>.json)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--detector", choices=["yolo", "mock"])
    ap.add_argument("--tracker", choices=["deepsort", "simple"])
    ap.add_argument("--no-mog", action="store_true", help="ablation : désactiver Dual-MOG2")
    ap.add_argument("--auto-scale", action="store_true",
                    help="ignorer l'homographie fournie (test de l'échelle par taille apparente)")
    ap.add_argument("--tol-before", type=float, default=2.0)
    ap.add_argument("--tol-after", type=float, default=10.0)
    ap.add_argument("--report", help="fichier JSON de résultats")
    args = ap.parse_args()

    gt_path = Path(args.gt) if args.gt else Path(args.source).with_suffix(".json")
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
    ov: dict = {"multimedia": {"display": False, "sound": False}}
    if args.detector:
        ov["detector"] = {"backend": args.detector}
    if args.tracker:
        ov["tracker"] = {"backend": args.tracker}
    if args.no_mog:
        ov["mog2"] = {"enabled": False}
    if gt.get("homography") and not args.auto_scale:
        ov["geometry"] = {"homography": gt["homography"]}
    cfg = load_config(args.config, ov)
    cfg.multimedia.output_dir = str(ROOT / cfg.multimedia.output_dir / "eval")

    cap, _ = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.video.fps_fallback
    ok, frame = cap.read()
    pipe = AbandonedLuggagePipeline(cfg, fps, frame.shape[:2], source=args.source)
    tev = TrackingEval() if gt.get("frames") else None
    idx, t0, n = 0, time.time(), 0
    while ok:
        res = pipe.process(frame, idx, idx / fps)
        if tev is not None:
            tev.update(gt["frames"].get(str(idx), []), res.persons + [
                type("T", (), {"bbox": o.bbox, "track_id": o.uid})() for o in res.objects if o.visible],
                pipe.scale)
        for ev in res.events:
            if ev.kind in ("ABANDON", "THEFT", "RECOVERED", "OWNER_RETURNED"):
                print(f"  [{ev.t:7.2f}s] {ev.kind} B{ev.luggage_id % 10000}")
        idx += 1
        n += 1
        ok, frame = cap.read()
    elapsed = time.time() - t0
    pipe.close()

    expected = gt.get("expected_alerts", [])
    report = {"source": args.source, "frames": n, "fps": n / max(elapsed, 1e-6),
              "tracker": pipe.tracker.backend, "mog2": not args.no_mog,
              "distance": pipe.geo.mode, "events": {}}
    for kind in ("ABANDON", "THEFT"):
        tp, fn, fp, errs = match_events(expected, pipe.all_events, kind, args.tol_before, args.tol_after)
        report["events"][kind] = {
            "VP": tp, "FN": fn, "FP": fp,
            "precision": tp / max(1, tp + fp), "rappel": tp / max(1, tp + fn),
            "erreur_temporelle_moy_s": float(np.mean(np.abs(errs))) if errs else None,
            "erreurs_s": [round(e, 2) for e in errs],
        }
    if tev is not None:
        report["tracking"] = tev.summary()

    print("\n================ RÉSULTATS ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
