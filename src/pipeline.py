"""Orchestration du pipeline complet, image par image.

    flux → prétraitement ─┬─► YOLOv8 ──► DeepSORT ──┐
                          └─► Dual-MOG2 ────────────┴─► fusion ─► association
                                                          ─► automate ─► multimédia
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .abandoned_fsm import AbandonFSM  # noqa: F401  (ré-export pratique)
from .association import OwnerAssociator
from .detector import build_detector
from .fusion import LuggageObject, LuggageRegistry
from .geometry import GroundGeometry
from .mog2_detector import DualMOG2
from .multimedia_ui import AlertSound, EvidenceRecorder, PrivacyFilter, Visualizer
from .preprocessing import Preprocessor
from .structures import LUGGAGE, PERSON, AlertEvent, LuggageState, Track
from .tracker import MultiClassTracker

EVENT_MESSAGES = {
    "ABANDON": "Bagage abandonné : propriétaire éloigné au-delà du seuil",
    "THEFT": "Bagage emporté par une personne autre que le propriétaire",
    "RECOVERED": "Bagage récupéré par son propriétaire",
    "OWNER_RETURNED": "Retour du propriétaire : alerte levée",
    "COUNTDOWN_START": "Propriétaire éloigné : début du compte à rebours",
}


@dataclass
class FrameResult:
    frame_idx: int
    t: float
    annotated: np.ndarray
    persons: list[Track]
    objects: list[LuggageObject]
    events: list[AlertEvent]
    stats: dict = field(default_factory=dict)


class AbandonedLuggagePipeline:
    def __init__(self, cfg, fps: float, frame_shape: tuple[int, int], source: str | None = None,
                 record: bool = True):
        """frame_shape = (hauteur, largeur) de la vidéo d'origine."""
        self.cfg = cfg
        self.fps = fps
        h0, w0 = frame_shape
        pw = int(cfg.video.process_width or w0)
        self.scale = pw / float(w0)
        self.work_h = int(round(h0 * self.scale))

        self.pre = Preprocessor(cfg.preprocessing, pw)
        self.detector = build_detector(cfg.detector, source, scale=self.scale)
        self.tracker = MultiClassTracker(cfg.tracker)
        self.mog = DualMOG2(cfg.mog2, fps) if cfg.mog2.enabled else None
        self.geo = GroundGeometry(cfg.geometry, self.work_h)
        self.registry = LuggageRegistry(cfg.fusion, cfg.alert, use_mog=self.mog is not None,
                                        frame_size=(pw, self.work_h))
        self.assoc = OwnerAssociator(cfg.association, self.geo)
        mm = cfg.multimedia
        self.viz = Visualizer(cfg.alert, self.geo, mm.show_minimap)
        self.privacy = PrivacyFilter(mm.privacy_mode)
        self.recorder = EvidenceRecorder(mm.output_dir, fps / max(1, cfg.video.frame_stride),
                                         mm.clip_pre_s, mm.clip_post_s) if record else None
        self.sound = AlertSound(mm.sound)
        self.alert_count = 0
        self.all_events: list[AlertEvent] = []
        self._fps_ema = 0.0
        self._last_tick = None

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray, frame_idx: int, t: float) -> FrameResult:
        tick = time.perf_counter()
        resized, enhanced = self.pre(frame)

        # II. détection sémantique
        dets = self.detector(resized, frame_idx)
        persons_d = [d for d in dets if d.category == PERSON]
        luggage_d = [d for d in dets if d.category == LUGGAGE]
        for d in persons_d:
            self.geo.observe_person(d.bbox)

        # V(a). suivi multi-objets
        persons, luggage = self.tracker.update(persons_d, luggage_d, resized)

        # III. objets immobiles (les personnes ne peuvent pas devenir « statiques »)
        blobs = self.mog.update(enhanced, [d.bbox for d in persons_d]) if self.mog else []

        # IV. fusion  +  V(b). association
        objects = self.registry.update(t, luggage, blobs, self.mog, persons)
        self.assoc.update(t, objects, persons)

        # VI. automate d'états
        events: list[AlertEvent] = []
        for o in objects:
            kinds = o.fsm.update(
                t,
                is_static=o.is_static(),
                confirmed=o.confirmed(self.mog is not None),
                owner_id=o.owner_id,
                owner_dist=o.owner_dist,
                owner_absent_for=self.assoc.owner_seen_recently(o.owner_id, t),
                carrier_id=o.carrier_id,
            )
            for k in kinds:
                events.append(AlertEvent(
                    kind=k, luggage_id=o.uid, owner_id=o.owner_id, t=round(t, 2),
                    frame_idx=frame_idx, bbox=[round(float(v) / self.scale, 1) for v in o.bbox],
                    distance_m=None if o.owner_dist is None else round(o.owner_dist, 2),
                    message=EVENT_MESSAGES.get(k, k),
                    extra={"label": o.label, "carrier": o.carrier_id,
                           "away_s": round(o.fsm.elapsed, 1)}))

        # VII. rendu multimédia
        out = resized.copy()
        if self.cfg.multimedia.privacy_blur:
            keep = {o.owner_id for o in objects if o.owner_id is not None}
            keep |= {o.carrier_id for o in objects if o.carrier_id is not None}
            out = self.privacy.apply(out, persons, keep)

        now = time.perf_counter()
        if self._last_tick is not None:
            inst = 1.0 / max(1e-6, now - self._last_tick)
            self._fps_ema = inst if self._fps_ema == 0 else 0.9 * self._fps_ema + 0.1 * inst
        self._last_tick = now

        stats = {
            "fps": self._fps_ema,
            "persons": len(persons),
            "luggage": len(objects),
            "suspects": sum(o.fsm.state == LuggageState.SUSPECT for o in objects),
            "alerts": self.alert_count + sum(e.kind == "ABANDON" for e in events),
            "proc_ms": (now - tick) * 1000,
        }
        annotated = self.viz.draw(out, t, persons, objects, stats)

        if self.recorder is not None:
            self.recorder.push(annotated)
        for ev in events:
            if ev.kind in ("ABANDON", "THEFT"):
                self.alert_count += ev.kind == "ABANDON"
                self.sound.play(ev.kind)
                if self.recorder is not None:
                    self.recorder.trigger(ev, annotated)
            elif ev.kind in ("RECOVERED", "OWNER_RETURNED") and self.recorder is not None:
                self.recorder.log_only(ev)
        self.all_events.extend(events)
        return FrameResult(frame_idx, t, annotated, persons, objects, events, stats)

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()


def open_source(src: str | int):
    """Ouvre un fichier vidéo, un dossier d'images ou une webcam."""
    import cv2

    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return cv2.VideoCapture(int(src)), True
    p = Path(src)
    if not p.exists():
        raise FileNotFoundError(f"Source vidéo introuvable : {src}")
    if p.is_dir():   # séquence d'images (ex. PETS 2006 en JPEG)
        pattern = sorted(x for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        if not pattern:
            raise FileNotFoundError(f"Aucune image dans {src}")
        first = pattern[0]
        digits = "".join(ch for ch in first.stem if ch.isdigit())
        prefix = first.stem[: len(first.stem) - len(digits)]
        seq = str(p / f"{prefix}%0{len(digits)}d{first.suffix}")
        return cv2.VideoCapture(seq, cv2.CAP_IMAGES), False
    return cv2.VideoCapture(str(p)), False
