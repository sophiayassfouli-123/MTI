"""Étape IV — Fusion spatio-sémantique Dual-MOG2 ∩ YOLOv8.

Le registre ``LuggageRegistry`` maintient un objet ``LuggageObject`` par bagage
réel, indépendamment des aléas du tracker :

* **Sémantique** (YOLO + tracker) : « c'est un bagage » et « il ne bouge plus »
  (déplacement du centre < ``static_motion_px`` pendant ``static_confirm_s``).
* **Photométrique** (Dual-MOG2) : « ces pixels sont devenus statiques par
  rapport au décor permanent ». Une ombre ou un reflet n'est jamais classé
  bagage par YOLO ; un faux positif YOLO sur le décor fixe n'apparaît jamais
  dans le masque statique (il fait partie du fond lent). Seule la conjonction
  des deux valide un **bagage statique confirmé**.

Gestion des occlusions : un bagage confirmé que YOLO ne voit plus (passant
devant) reste en mémoire tant que le masque statique le couvre encore, ou
pendant ``memory_s`` secondes. Un changement d'identifiant du tracker sur un
bagage immobile est rattrapé par recouvrement spatial (IoU).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .abandoned_fsm import AbandonFSM
from .mog2_detector import DualMOG2, StaticBlob
from .structures import LUGGAGE, Track, iou


@dataclass
class LuggageObject:
    uid: int
    bbox: np.ndarray
    label: str
    first_seen: float
    last_seen: float
    track_ids: set = field(default_factory=set)
    history: deque = field(default_factory=lambda: deque(maxlen=600))   # (t, cx, cy)
    static_since: float | None = None
    mog_confirmed: bool = False
    mog_coverage: float = 0.0
    visible: bool = True
    carrier_id: int | None = None
    owner_id: int | None = None
    owner_dist: float | None = None
    owner_assigned_at: float | None = None
    fsm: AbandonFSM | None = None
    from_mog_only: bool = False

    @property
    def foot(self) -> np.ndarray:
        x1, _, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, y2], dtype=np.float32)

    @property
    def center(self) -> np.ndarray:
        return (self.bbox[:2] + self.bbox[2:]) / 2.0

    def is_static(self) -> bool:
        return self.static_since is not None

    def confirmed(self, use_mog: bool) -> bool:
        return self.is_static() and (self.mog_confirmed or not use_mog)


class LuggageRegistry:
    def __init__(self, cfg_fusion, cfg_alert, use_mog: bool, frame_size: tuple[int, int] | None = None):
        self.cfg = cfg_fusion
        self.frame_size = frame_size        # (largeur, hauteur) de l'image de travail
        self.removed_last: list = []
        self.cfg_alert = cfg_alert
        self.use_mog = use_mog
        self.objects: dict[int, LuggageObject] = {}
        self._next_unknown = 50000

    # ------------------------------------------------------------------
    def _find(self, trk: Track) -> LuggageObject | None:
        for obj in self.objects.values():
            if trk.track_id in obj.track_ids:
                return obj
        # ré-identification spatiale : nouvel ID sur un bagage déjà connu
        best, best_iou = None, 0.3
        for obj in self.objects.values():
            if obj.visible and not obj.is_static():
                continue
            ov = iou(obj.bbox, trk.bbox)
            if ov > best_iou:
                best, best_iou = obj, ov
        return best

    def _update_static(self, obj: LuggageObject, t: float) -> None:
        """Immobilité : déplacement max du centre dans la fenêtre récente."""
        win = self.cfg.static_confirm_s
        recent = [(ht, x, y) for ht, x, y in obj.history if t - ht <= win]
        if not recent or t - obj.first_seen < win * 0.8:
            obj.static_since = None
            return
        # un objet coupé par le bord de l'image (en train d'entrer/sortir) n'est pas « déposé »
        if obj.static_since is None and self.frame_size is not None:
            w, h = self.frame_size
            x1, y1, x2, y2 = obj.bbox
            if x1 <= 3 or y1 <= 3 or x2 >= w - 3 or y2 >= h - 3:
                return
        pts = np.array([(x, y) for _, x, y in recent])
        spread = float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
        size = float(np.hypot(*(obj.bbox[2:] - obj.bbox[:2])))
        tol = max(self.cfg.static_motion_px, 0.12 * size)
        if spread <= tol:
            if obj.static_since is None:
                obj.static_since = recent[0][0]
        else:
            obj.static_since = None
            obj.mog_confirmed = False

    # ------------------------------------------------------------------
    def update(self, t: float, luggage_tracks: list[Track], blobs: list[StaticBlob],
               mog: DualMOG2 | None, person_tracks: list[Track]) -> list[LuggageObject]:
        seen: set[int] = set()

        for trk in luggage_tracks:
            obj = self._find(trk)
            if obj is None:
                obj = LuggageObject(trk.track_id, trk.bbox.copy(), trk.label, t, t)
                obj.fsm = AbandonFSM(self.cfg_alert)
                self.objects[obj.uid] = obj
            obj.track_ids.add(trk.track_id)
            # lissage : un bagage immobile ne « tremble » pas
            alpha = 0.2 if obj.is_static() else 0.7
            obj.bbox = (1 - alpha) * obj.bbox + alpha * trk.bbox
            obj.last_seen = t
            obj.visible = True
            obj.label = trk.label or obj.label
            obj.history.append((t, *obj.center))
            seen.add(obj.uid)

        # objets statiques inconnus (option) : blobs MOG sans bagage YOLO associé
        if self.cfg.accept_unknown_static:
            for blob in blobs:
                if any(iou(blob.bbox, o.bbox) > 0.2 for o in self.objects.values()):
                    continue
                if any(iou(blob.bbox, p.bbox) > 0.05 for p in person_tracks):
                    continue
                obj = LuggageObject(self._next_unknown, blob.bbox.copy(), "objet inconnu", t, t,
                                    from_mog_only=True)
                obj.fsm = AbandonFSM(self.cfg_alert)
                obj.mog_confirmed = True
                self._next_unknown += 1
                self.objects[obj.uid] = obj

        removed = []
        for obj in list(self.objects.values()):
            if mog is not None:
                obj.mog_coverage = mog.static_coverage(obj.bbox)
            if obj.uid not in seen:
                obj.visible = False
                still_there = obj.is_static() and obj.mog_coverage >= self.cfg.min_overlap * 0.6
                if obj.from_mog_only and obj.mog_coverage >= self.cfg.min_overlap:
                    still_there = True
                if still_there and t - obj.last_seen < self.cfg.memory_s * 4:
                    # occulté mais toujours physiquement présent (masque statique)
                    obj.history.append((t, *obj.center))
                    seen.add(obj.uid)
                elif t - obj.last_seen > self.cfg.memory_s or not obj.is_static():
                    if t - obj.last_seen > (self.cfg.memory_s if obj.is_static() else 1.5):
                        removed.append(obj)
                        continue
            self._update_static(obj, t)
            if obj.is_static() and obj.mog_coverage >= self.cfg.min_overlap:
                obj.mog_confirmed = True

        for obj in removed:
            del self.objects[obj.uid]
        self.removed_last = removed
        return list(self.objects.values())
