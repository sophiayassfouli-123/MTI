"""Point d'entrée en ligne de commande.

Exemples :
    python main.py --source data/videos_test/demo_synthetique.mp4 --detector mock
    python main.py --source data/ABODA/video1.avi
    python main.py --source 0                       # webcam
    python main.py --source video.mp4 --blur --save --no-display

Touches pendant l'affichage :  [espace] pause   [d] vue debug MOG2   [q]/[Échap] quitter
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# console Windows : forcer l'UTF-8 (accents, flèches)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.pipeline import AbandonedLuggagePipeline, open_source  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Détection de bagages abandonnés (Dual-MOG2 + YOLOv8 + DeepSORT)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--source", help="vidéo, dossier d'images ou index webcam")
    ap.add_argument("--detector", choices=["yolo", "mock"], help="back-end de détection")
    ap.add_argument("--tracker", choices=["deepsort", "simple"])
    ap.add_argument("--weights", help="poids YOLO (.pt)")
    ap.add_argument("--blur", action="store_true", help="flouter les passants non impliqués")
    ap.add_argument("--save", action="store_true", help="enregistrer la vidéo annotée complète")
    ap.add_argument("--no-display", action="store_true", help="mode sans fenêtre (serveur)")
    ap.add_argument("--abandon-s", type=float, help="durée d'éloignement avant alerte (s)")
    ap.add_argument("--max-frames", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    ov: dict = {}
    if args.detector:
        ov.setdefault("detector", {})["backend"] = args.detector
    if args.weights:
        ov.setdefault("detector", {})["weights"] = args.weights
    if args.tracker:
        ov.setdefault("tracker", {})["backend"] = args.tracker
    if args.blur:
        ov.setdefault("multimedia", {})["privacy_blur"] = True
    if args.save:
        ov.setdefault("multimedia", {})["save_annotated_video"] = True
    if args.no_display:
        ov.setdefault("multimedia", {})["display"] = False
    if args.abandon_s:
        ov.setdefault("alert", {})["abandon_s"] = args.abandon_s
    cfg = load_config(args.config, ov)

    source = args.source or cfg.video.source
    if isinstance(source, str) and not source.isdigit() and not Path(source).is_absolute():
        cand = ROOT / source
        source = str(cand) if cand.exists() else source
    cap, live = open_source(source)
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la source : {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.video.fps_fallback
    if fps <= 1 or fps > 120:
        fps = cfg.video.fps_fallback
    ok, frame = cap.read()
    if not ok:
        sys.exit("Flux vide.")
    print(f"[main] source={source}  {frame.shape[1]}x{frame.shape[0]} @ {fps:.1f} FPS")

    pipe = AbandonedLuggagePipeline(cfg, fps, frame.shape[:2], source=str(source))
    print(f"[main] tracker={pipe.tracker.backend}  MOG2={'oui' if pipe.mog else 'non'}")

    writer = None
    out_dir = ROOT / cfg.multimedia.output_dir
    stride = max(1, int(cfg.video.frame_stride))
    display = cfg.multimedia.display
    show_debug = False
    idx = 0
    t_start = time.time()
    try:
        while ok:
            if idx % stride == 0:
                t = (time.time() - t_start) if live else idx / fps
                res = pipe.process(frame, idx, t)
                view = res.annotated
                for ev in res.events:
                    print(f"  [{ev.t:7.2f}s] {ev.kind:15s} bagage B{ev.luggage_id % 10000} "
                          f"proprio=P{ev.owner_id}  d={ev.distance_m} m  — {ev.message}")
                if cfg.multimedia.save_annotated_video:
                    if writer is None:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        path = out_dir / f"annote_{Path(str(source)).stem}.mp4"
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps / stride, (view.shape[1], view.shape[0]))
                        print(f"[main] vidéo annotée → {path}")
                    writer.write(view)
                if display:
                    if show_debug and pipe.mog is not None:
                        dbg = pipe.mog.debug_view((view.shape[1], view.shape[0] // 3))
                        view = cv2.vconcat([view, dbg])
                    cv2.imshow("Bagages abandonnes - ENSA Kenitra", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("d"):
                        show_debug = not show_debug
                    if key == ord(" "):
                        cv2.waitKey(0)
            idx += 1
            if args.max_frames and idx >= args.max_frames:
                break
            ok, frame = cap.read()
    finally:
        cap.release()
        pipe.close()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    n_abandon = sum(e.kind == "ABANDON" for e in pipe.all_events)
    print(f"\n[main] {idx} images en {elapsed:.1f} s ({idx / max(elapsed, 1e-6):.1f} FPS) — "
          f"{n_abandon} alerte(s) d'abandon")
    if pipe.recorder is not None:
        print(f"[main] journal : {pipe.recorder.jsonl}")


if __name__ == "__main__":
    main()
