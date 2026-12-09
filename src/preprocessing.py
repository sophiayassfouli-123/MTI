"""Étape I — Acquisition et prétraitement vidéo.

* Redimensionnement à une largeur de travail fixe.
* Normalisation du contraste par CLAHE appliquée sur la luminance (espace LAB)
  pour stabiliser l'analyse face aux variations d'éclairage et aux ombres.
* Débruitage léger (gaussien ou bilatéral) pour éviter les faux pixels
  de premier plan dans la soustraction de fond.
"""
from __future__ import annotations

import cv2
import numpy as np


class Preprocessor:
    def __init__(self, cfg, process_width: int | None = None):
        self.cfg = cfg
        self.process_width = process_width
        self.clahe = cv2.createCLAHE(
            clipLimit=float(cfg.get("clahe_clip_limit", 2.0)),
            tileGridSize=(int(cfg.get("clahe_tile_grid", 8)),) * 2,
        )

    def resize(self, frame: np.ndarray) -> np.ndarray:
        if not self.process_width:
            return frame
        h, w = frame.shape[:2]
        if w == self.process_width:
            return frame
        scale = self.process_width / float(w)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(frame, (self.process_width, int(round(h * scale))), interpolation=interp)

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        if self.cfg.get("clahe", True):
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = self.clahe.apply(l_chan)
            out = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        mode = self.cfg.get("denoise", "gaussian")
        k = int(self.cfg.get("denoise_kernel", 3)) | 1
        if mode == "gaussian" and k > 1:
            out = cv2.GaussianBlur(out, (k, k), 0)
        elif mode == "bilateral":
            out = cv2.bilateralFilter(out, k + 2, 40, 40)
        return out

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Retourne (image redimensionnée brute, image améliorée)."""
        resized = self.resize(frame)
        return resized, self.enhance(resized)
