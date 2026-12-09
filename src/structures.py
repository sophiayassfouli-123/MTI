"""Structures de données partagées par tous les modules du pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

PERSON = "person"
LUGGAGE = "luggage"


@dataclass
class Detection:
    """Une détection brute (sortie du détecteur)."""
    bbox: np.ndarray            # [x1, y1, x2, y2] en pixels
    conf: float
    category: str               # PERSON | LUGGAGE
    label: str = ""             # nom de classe d'origine (suitcase, backpack…)

    @property
    def foot(self) -> np.ndarray:
        """Point de contact au sol (milieu du bord inférieur)."""
        x1, _, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, y2], dtype=np.float32)


@dataclass
class Track:
    """Une piste suivie avec identifiant persistant."""
    track_id: int
    bbox: np.ndarray
    category: str
    label: str = ""
    conf: float = 0.0
    age: int = 0
    time_since_update: int = 0

    @property
    def foot(self) -> np.ndarray:
        x1, _, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, y2], dtype=np.float32)

    @property
    def center(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])


class LuggageState(str, Enum):
    """Automate d'états : Porté → Déposé → Suspect → Abandonné → Récupéré."""
    CARRIED = "PORTE"
    DEPOSITED = "DEPOSE"          # immobile, propriétaire ≤ near_m
    WARNING = "AVERTISSEMENT"     # propriétaire entre near_m et far_m
    SUSPECT = "SUSPECT"           # propriétaire > far_m, compte à rebours actif
    ABANDONED = "ABANDONNE"       # alerte déclenchée
    RECOVERED = "RECUPERE"        # repris par le propriétaire
    THEFT = "RETIRE_PAR_TIERS"    # emporté par une autre personne

    @property
    def label_fr(self) -> str:
        return {
            "PORTE": "Porté",
            "DEPOSE": "Surveillé",
            "AVERTISSEMENT": "Avertissement",
            "SUSPECT": "Suspect",
            "ABANDONNE": "ABANDON !",
            "RECUPERE": "Récupéré",
            "RETIRE_PAR_TIERS": "Retiré par un tiers",
        }[self.value]


# Couleurs BGR par état (cadre vert / orange / rouge du cahier des charges)
STATE_COLORS = {
    LuggageState.CARRIED: (200, 200, 200),
    LuggageState.DEPOSITED: (80, 200, 60),
    LuggageState.WARNING: (0, 165, 255),
    LuggageState.SUSPECT: (0, 110, 255),
    LuggageState.ABANDONED: (40, 40, 230),
    LuggageState.RECOVERED: (230, 180, 50),
    LuggageState.THEFT: (200, 40, 200),
}


@dataclass
class AlertEvent:
    """Événement émis par l'automate (journalisé + clip preuve)."""
    kind: str                   # ABANDON | THEFT | RECOVERED | SUSPECT
    luggage_id: int
    owner_id: int | None
    t: float                    # temps vidéo (s)
    frame_idx: int
    bbox: list
    distance_m: float | None
    message: str = ""
    snapshot: str | None = None
    clip: str | None = None
    extra: dict = field(default_factory=dict)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Part de la boîte a couverte par la boîte b."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return float(inter / area_a)
