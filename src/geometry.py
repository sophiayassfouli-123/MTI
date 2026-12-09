"""Distance métrique corrigée de la perspective.

Deux méthodes, choisies automatiquement :

1. **Homographie** (précise) : 4+ repères au sol cliqués avec
   ``tools/calibrate.py`` → matrice H (image → plan du sol en mètres).
   La distance est calculée entre les *points de contact au sol*.

2. **Taille apparente** (automatique, sans calibration) : dans une vue en
   plongée, la hauteur en pixels d'une personne varie (quasi) linéairement
   avec l'ordonnée de ses pieds : ``h(y) = a·y + b``. On ajuste cette droite
   en ligne (moindres carrés robustes) sur toutes les personnes observées.
   L'échelle locale vaut ``h(y) / 1,70 m`` pixels par mètre, et la distance
   entre deux points est mesurée avec l'échelle de leur ordonnée moyenne
   (avec une correction d'anisotropie pour l'axe vertical, compressé par la
   perspective).
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class GroundGeometry:
    def __init__(self, cfg, frame_height: int):
        self.cfg = cfg
        self.H = None
        if cfg.get("homography") is not None:
            self.H = np.asarray(cfg.homography, dtype=np.float64).reshape(3, 3)
        self.person_h = float(cfg.person_height_m)
        self.default_ppm = float(cfg.default_px_per_m)
        self.frame_height = frame_height
        self.samples: deque = deque(maxlen=2000)
        self.coef: tuple[float, float] | None = None   # (a, b) de h(y) = a*y + b
        self._since_fit = 0
        # compression verticale de la perspective (≈ sin(angle de plongée))
        self.vertical_factor = 0.6

    @property
    def mode(self) -> str:
        if self.H is not None:
            return "homographie"
        return "taille apparente" if self.coef is not None else "échelle par défaut"

    # ------------------------------------------------------------------
    def observe_person(self, bbox: np.ndarray) -> None:
        """Alimente le modèle h(y) avec une personne détectée (debout, entière)."""
        x1, y1, x2, y2 = bbox
        h, w = y2 - y1, x2 - x1
        if h < 20 or h < 1.3 * w or y2 >= self.frame_height - 2:   # coupée ou atypique
            return
        self.samples.append((float(y2), float(h)))
        self._since_fit += 1
        if len(self.samples) >= 30 and self._since_fit >= 15:
            self._fit()
            self._since_fit = 0

    def _fit(self) -> None:
        data = np.array(self.samples)
        y, h = data[:, 0], data[:, 1]
        if np.ptp(y) < 0.1 * self.frame_height:
            # personnes toutes à la même profondeur : échelle constante
            self.coef = (0.0, float(np.median(h)))
            return
        a, b = np.polyfit(y, h, 1)
        for _ in range(2):  # réajustement robuste (rejet des valeurs aberrantes)
            res = np.abs(h - (a * y + b))
            keep = res < 2.5 * (np.median(res) + 1e-6)
            if keep.sum() < 10:
                break
            a, b = np.polyfit(y[keep], h[keep], 1)
        self.coef = (float(a), float(b))

    def px_per_m(self, y: float) -> float:
        if self.coef is None:
            return self.default_ppm
        a, b = self.coef
        return max(5.0, (a * y + b) / self.person_h)

    # ------------------------------------------------------------------
    def to_ground(self, pt: np.ndarray) -> np.ndarray | None:
        if self.H is None:
            return None
        p = cv2.perspectiveTransform(np.array([[pt]], dtype=np.float64), self.H)
        return p[0, 0]

    def distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Distance au sol en mètres entre deux points image (pieds / base du sac)."""
        if self.H is not None:
            g1, g2 = self.to_ground(p1), self.to_ground(p2)
            return float(np.linalg.norm(g1 - g2))
        ppm = self.px_per_m((p1[1] + p2[1]) / 2.0)
        dx = (p1[0] - p2[0]) / ppm
        dy = (p1[1] - p2[1]) / (ppm * self.vertical_factor)
        return float(np.hypot(dx, dy))

    def radius_ellipse(self, center: np.ndarray, radius_m: float) -> tuple[tuple[int, int], tuple[int, int]]:
        """Demi-axes (px) d'une ellipse au sol de rayon donné (pour l'affichage)."""
        ppm = self.px_per_m(center[1])
        return ((int(center[0]), int(center[1])),
                (int(radius_m * ppm), int(radius_m * ppm * self.vertical_factor)))
