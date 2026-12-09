"""Étape II — Détection sémantique des personnes et des bagages.

Deux back-ends :
* ``YoloDetector``  : Ultralytics YOLOv8 (modèle fine-tuné ou COCO pré-entraîné).
  Les noms de classes sont projetés sur deux catégories internes
  (``person`` / ``luggage``) ce qui rend le code indépendant du modèle.
* ``MockDetector``  : relit des détections depuis un fichier JSON (vérité
  terrain produite par ``tools/make_synthetic_video.py``). Il permet de
  tester toute la logique (fusion, suivi, automate) sans GPU ni PyTorch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .structures import LUGGAGE, PERSON, Detection


class YoloDetector:
    def __init__(self, cfg):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Ultralytics n'est pas installé : pip install ultralytics "
                "(ou utilisez detector.backend: mock pour un test sans GPU)."
            ) from exc

        weights = Path(cfg.weights)
        if not weights.exists():
            print(f"[detector] {weights} introuvable -> repli sur {cfg.fallback_weights} (COCO)")
            weights = cfg.fallback_weights
        self.model = YOLO(str(weights))
        self.cfg = cfg
        names = self.model.names
        person_set = {n.lower() for n in cfg.person_classes}
        luggage_set = {n.lower() for n in cfg.luggage_classes}
        self.class_map: dict[int, str] = {}
        for idx, name in names.items():
            if name.lower() in person_set:
                self.class_map[idx] = PERSON
            elif name.lower() in luggage_set:
                self.class_map[idx] = LUGGAGE
        self.names = names
        self.min_conf = min(cfg.conf_person, cfg.conf_luggage)
        # Un modèle fine-tuné sur un jeu « bagages seuls » (ex. LuggageDataset v6i)
        # ne connaît pas la classe person : on lui adjoint le modèle COCO pour les personnes.
        self.person_model = None
        if PERSON not in self.class_map.values() and str(weights) != str(cfg.fallback_weights):
            self.person_model = YOLO(str(cfg.fallback_weights))
            self.person_ids = [i for i, n in self.person_model.names.items() if n.lower() in person_set]
            print(f"[detector] {weights} sans classe person -> personnes détectées par {cfg.fallback_weights}")
        print(f"[detector] YOLO chargé ({weights}) — classes utilisées : "
              f"{[names[i] for i in self.class_map]}")

    def __call__(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        res = self.model.predict(
            frame,
            conf=self.min_conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            classes=list(self.class_map.keys()),
            device=self.cfg.device or None,
            verbose=False,
        )[0]
        dets: list[Detection] = []
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
        clss = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else []
        for box, conf, cls in zip(boxes, confs, clss):
            cat = self.class_map.get(int(cls))
            if cat is None:
                continue
            thr = self.cfg.conf_person if cat == PERSON else self.cfg.conf_luggage
            if conf < thr:
                continue
            dets.append(Detection(box.astype(np.float32), float(conf), cat, self.names[int(cls)]))
        if self.person_model is not None:
            pres = self.person_model.predict(frame, conf=self.cfg.conf_person, iou=self.cfg.iou,
                                             imgsz=self.cfg.imgsz, classes=self.person_ids,
                                             device=self.cfg.device or None, verbose=False)[0]
            if pres.boxes is not None:
                for box, conf in zip(pres.boxes.xyxy.cpu().numpy(), pres.boxes.conf.cpu().numpy()):
                    dets.append(Detection(box.astype(np.float32), float(conf), PERSON, "person"))
        return dets


class MockDetector:
    """Rejoue des détections annotées : {"frames": {"12": [{"bbox":[..], "cls":"person"}]}}.

    Les boîtes du JSON sont exprimées dans la résolution d'origine de la vidéo ;
    ``scale`` les ramène à la résolution de travail. Un léger bruit et des
    détections manquées aléatoires simulent un vrai détecteur.
    """

    def __init__(self, json_path: str | Path, scale: float = 1.0,
                 miss_rate: float = 0.05, jitter_px: float = 1.5, seed: int = 0):
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.frames = data["frames"]
        self.scale = scale
        self.miss_rate = miss_rate
        self.jitter = jitter_px
        self.rng = np.random.default_rng(seed)

    def __call__(self, frame: np.ndarray, frame_idx: int = 0) -> list[Detection]:
        dets = []
        for obj in self.frames.get(str(frame_idx), []):
            if self.rng.random() < self.miss_rate:
                continue
            box = np.array(obj["bbox"], dtype=np.float32) * self.scale
            box += self.rng.normal(0, self.jitter, 4).astype(np.float32)
            cat = PERSON if obj["cls"] == "person" else LUGGAGE
            dets.append(Detection(box, 0.9, cat, obj["cls"]))
        return dets


def build_detector(cfg, source: str | None = None, scale: float = 1.0):
    if cfg.backend == "mock":
        gt = Path(str(source)).with_suffix(".json") if source else None
        if gt is None or not gt.exists():
            raise FileNotFoundError(f"Détecteur mock : fichier {gt} introuvable")
        return MockDetector(gt, scale=scale)
    return YoloDetector(cfg)
