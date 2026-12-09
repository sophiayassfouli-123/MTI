"""Étape III — Détection des objets immobiles par Dual-MOG2.

Principe (soustraction de fond à double vitesse) :

* modèle **LENT**  (absorption ~10 min) : retient uniquement le décor permanent.
  Un bagage récemment posé y reste au premier plan pendant longtemps.
* modèle **RAPIDE** (absorption ~1,5 s) : absorbe très vite tout objet arrêté.

Taux d'apprentissage : avec ``backgroundRatio = 0.9``, la composante d'un
objet immobile entre dans le fond lorsque le poids de l'ancien fond
``(1-α)^N`` passe sous 0,9, d'où ``α = -ln(0,9) / N`` pour une absorption
en N images. On règle donc directement un *temps d'absorption* en secondes.

Un pixel est candidat « statique » lorsque ::

        FG_lent = 1   ET   FG_rapide = 0

c.-à-d. il diffère du décor permanent mais ne bouge plus. Pour être robuste
au bruit, on accumule une carte d'**évidence temporelle** (incrémentée quand
le pixel est candidat, décrémentée sinon) : seul un pixel candidat pendant
``static_confirm_s`` secondes devient réellement statique. Les ombres (valeur
127 en sortie de MOG2) sont traitées comme du fond. Un filtrage morphologique
(ouverture + fermeture) nettoie enfin le masque avant l'extraction des blobs.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StaticBlob:
    bbox: np.ndarray        # [x1, y1, x2, y2] à la résolution de travail
    area: float
    maturity: float         # évidence moyenne normalisée ∈ [0, 1]


class DualMOG2:
    def __init__(self, cfg, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.scale = float(cfg.get("scale", 0.5))
        # α = -ln(backgroundRatio) / N : l'objet rejoint le fond après N images
        ratio = 0.9
        self.lr_long = -np.log(ratio) / max(1.0, cfg.long_absorb_s * fps)
        self.lr_short = -np.log(ratio) / max(1.0, cfg.short_absorb_s * fps)
        self.long_model = cv2.createBackgroundSubtractorMOG2(
            history=int(1 / self.lr_long), varThreshold=cfg.var_threshold, detectShadows=True)
        self.short_model = cv2.createBackgroundSubtractorMOG2(
            history=int(1 / self.lr_short), varThreshold=cfg.var_threshold, detectShadows=True)
        for m in (self.long_model, self.short_model):
            m.setBackgroundRatio(ratio)
        self.confirm_frames = max(1, int(cfg.static_confirm_s * fps))
        self.decay = int(cfg.get("evidence_decay", 2))
        self.evidence: np.ndarray | None = None
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_open,) * 2)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_close,) * 2)
        self.frames_seen = 0
        # sorties de debug (pour le tableau de bord)
        self.fg_long = self.fg_short = self.static_mask = None

    def _small(self, frame: np.ndarray) -> np.ndarray:
        if self.scale == 1.0:
            return frame
        return cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def update(self, frame: np.ndarray, ignore_boxes: list[np.ndarray] | None = None) -> list[StaticBlob]:
        """Met à jour les deux modèles et renvoie les blobs statiques.

        ``ignore_boxes`` : boîtes de personnes en mouvement ; leurs pixels ne
        peuvent pas accumuler d'évidence (une personne qui attend debout n'est
        pas un bagage). Les boîtes sont exprimées à la résolution de travail.
        """
        small = self._small(frame)
        self.frames_seen += 1
        # Phase d'amorçage : apprentissage rapide du fond initial
        warm = self.frames_seen < 30
        fg_l = self.long_model.apply(small, learningRate=0.05 if warm else self.lr_long)
        fg_s = self.short_model.apply(small, learningRate=0.05 if warm else self.lr_short)
        long_fg = fg_l == 255        # 127 = ombre → ignorée
        short_fg = fg_s == 255
        candidate = long_fg & ~short_fg

        if ignore_boxes:
            person_mask = np.zeros(candidate.shape, dtype=bool)
            for b in ignore_boxes:
                x1, y1, x2, y2 = (np.asarray(b) * self.scale).astype(int)
                person_mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
            candidate &= ~person_mask

        if self.evidence is None:
            self.evidence = np.zeros(candidate.shape, dtype=np.int32)
        self.evidence[candidate] += 1
        self.evidence[~candidate] -= self.decay
        np.clip(self.evidence, 0, self.confirm_frames * 3, out=self.evidence)

        mask = (self.evidence >= self.confirm_frames).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        self.fg_long, self.fg_short, self.static_mask = fg_l, fg_s, mask
        if warm:
            return []
        return self._blobs(mask)

    def _blobs(self, mask: np.ndarray) -> list[StaticBlob]:
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total = mask.shape[0] * mask.shape[1]
        blobs: list[StaticBlob] = []
        inv = 1.0 / self.scale
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.cfg.min_blob_area or area > self.cfg.max_blob_area_ratio * total:
                continue
            ev = self.evidence[y:y + h, x:x + w]
            maturity = float(np.clip(ev.mean() / (self.confirm_frames * 3), 0, 1))
            bbox = np.array([x, y, x + w, y + h], dtype=np.float32) * inv
            blobs.append(StaticBlob(bbox, float(area) * inv * inv, maturity))
        return blobs

    def static_coverage(self, bbox: np.ndarray) -> float:
        """Part de la boîte (résolution de travail) couverte par le masque statique."""
        if self.static_mask is None:
            return 0.0
        x1, y1, x2, y2 = (np.asarray(bbox) * self.scale).astype(int)
        h, w = self.static_mask.shape
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = self.static_mask[y1:y2, x1:x2]
        return float((roi > 0).mean())

    def debug_view(self, size: tuple[int, int]) -> np.ndarray:
        """Mosaïque [FG lent | FG rapide | statique] pour le tableau de bord."""
        if self.fg_long is None:
            return np.zeros((size[1], size[0], 3), np.uint8)
        tiles = []
        for img, title, color in ((self.fg_long, "MOG2 lent", (255, 200, 80)),
                                  (self.fg_short, "MOG2 rapide", (80, 200, 255)),
                                  (self.static_mask, "Statique", (60, 60, 255))):
            t = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            t = cv2.resize(t, (size[0] // 3, size[1]))
            cv2.putText(t, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            tiles.append(t)
        return np.hstack(tiles)
