"""Étape V (a) — Suivi multi-objets et ré-identification.

* ``DeepSortTracker`` : DeepSORT (paquet ``deep-sort-realtime``) — filtre de
  Kalman + association hongroise + vecteurs d'apparence CNN (Re-ID) qui
  conservent les identifiants malgré les occlusions dans la foule.
* ``SimpleTracker``   : repli sans dépendance (IoU + distance + histogramme
  couleur HSV comme descripteur d'apparence léger), utile sur CPU modeste.

Deux instances indépendantes sont utilisées (personnes / bagages) afin
qu'un identifiant ne puisse jamais passer d'une personne à un sac.
Les identifiants des bagages sont décalés de 10 000 pour rester distincts.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .structures import Detection, Track, iou


# ---------------------------------------------------------------------------
# Descripteur d'apparence léger (pour le tracker de repli)
# ---------------------------------------------------------------------------
def color_signature(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    x1, x2 = np.clip([x1, x2], 0, w - 1)
    y1, y2 = np.clip([y1, y2], 0, h - 1)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([roi], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.flatten()


class _SimpleTrack:
    def __init__(self, tid: int, det: Detection, sig):
        self.id = tid
        self.bbox = det.bbox.copy()
        self.velocity = np.zeros(4, np.float32)
        self.det = det
        self.sig = sig
        self.hits = 1
        self.age = 1
        self.miss = 0

    def predict(self):
        self.bbox = self.bbox + self.velocity
        self.age += 1
        self.miss += 1

    def update(self, det: Detection, sig):
        new = det.bbox
        self.velocity = 0.6 * self.velocity + 0.4 * (new - self.bbox)
        self.bbox = 0.3 * self.bbox + 0.7 * new
        self.det = det
        if sig is not None:
            self.sig = sig if self.sig is None else 0.8 * self.sig + 0.2 * sig
        self.hits += 1
        self.miss = 0


class SimpleTracker:
    def __init__(self, max_age: int = 60, n_init: int = 3, id_offset: int = 0, coast: int = 3):
        self.max_age = max_age
        self.coast = coast
        self.n_init = n_init
        self.tracks: list[_SimpleTrack] = []
        self.next_id = 1 + id_offset

    def _cost(self, trk: _SimpleTrack, det: Detection, sig) -> float:
        ov = iou(trk.bbox, det.bbox)
        tc = (trk.bbox[:2] + trk.bbox[2:]) / 2
        dc = (det.bbox[:2] + det.bbox[2:]) / 2
        diag = np.hypot(*(trk.bbox[2:] - trk.bbox[:2])) + 1e-6
        dist = np.linalg.norm(tc - dc) / diag
        # gating spatial : plus permissif pour une piste perdue depuis longtemps
        if ov == 0 and dist > 1.0 + 0.05 * trk.miss:
            return 1e6
        app = 0.5
        if sig is not None and trk.sig is not None:
            app = cv2.compareHist(trk.sig.astype(np.float32), sig.astype(np.float32),
                                  cv2.HISTCMP_BHATTACHARYYA)
        return 0.5 * (1 - ov) + 0.25 * min(dist, 2.0) + 0.25 * app

    def update(self, dets: list[Detection], frame: np.ndarray) -> list[Track]:
        for t in self.tracks:
            t.predict()
        sigs = [color_signature(frame, d.bbox) for d in dets]
        unmatched = set(range(len(dets)))
        if self.tracks and dets:
            cost = np.array([[self._cost(t, d, s) for d, s in zip(dets, sigs)] for t in self.tracks])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 0.8:
                    self.tracks[r].update(dets[c], sigs[c])
                    unmatched.discard(c)
        for c in unmatched:
            self.tracks.append(_SimpleTrack(self.next_id, dets[c], sigs[c]))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.max_age]
        out = []
        for t in self.tracks:
            # une piste brièvement manquée « glisse » sur sa prédiction (≤ coast images)
            if t.hits >= self.n_init and t.miss <= self.coast:
                out.append(Track(t.id, t.bbox.copy(), t.det.category, t.det.label,
                                 t.det.conf, t.age, t.miss))
        return out


class DeepSortTracker:
    def __init__(self, cfg, id_offset: int = 0):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.ds = DeepSort(
            max_age=cfg.max_age,
            n_init=cfg.n_init,
            max_cosine_distance=cfg.max_cosine_distance,
            embedder=cfg.embedder,
            half=False,
            bgr=True,
        )
        self.offset = id_offset

    def update(self, dets: list[Detection], frame: np.ndarray) -> list[Track]:
        raw = []
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            raw.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], d.conf, d.category))
        tracks = self.ds.update_tracks(raw, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 3:
                continue
            box = t.to_ltrb(orig=True)
            if box is None:
                box = t.to_ltrb()
            ltrb = np.asarray(box, dtype=np.float32)
            cat = t.get_det_class() or (dets[0].category if dets else "")
            out.append(Track(int(t.track_id) + self.offset, ltrb, cat, cat,
                             float(t.det_conf or 0.0), int(t.age), int(t.time_since_update)))
        return out


class MultiClassTracker:
    """Façade : un tracker pour les personnes, un autre pour les bagages."""

    def __init__(self, cfg):
        backend = cfg.backend
        if backend == "deepsort":
            try:
                self.persons = DeepSortTracker(cfg, 0)
                self.luggage = DeepSortTracker(cfg, 10000)
                self.backend = "deepsort"
                return
            except Exception as exc:  # ImportError ou poids d'embedder manquants
                print(f"[tracker] DeepSORT indisponible ({exc}) -> tracker simple")
        self.persons = SimpleTracker(cfg.max_age, cfg.n_init, 0)
        self.luggage = SimpleTracker(cfg.max_age, cfg.n_init, 10000)
        self.backend = "simple"

    def update(self, persons: list[Detection], luggage: list[Detection], frame: np.ndarray):
        return self.persons.update(persons, frame), self.luggage.update(luggage, frame)
