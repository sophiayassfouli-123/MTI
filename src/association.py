"""Étape V (b) — Association propriétaire ↔ bagage et calcul de distance.

* **Porteur** : un bagage qui se déplace et chevauche une personne est
  « porté » par cette personne (identifiant mémorisé dans un historique).
* **Liaison causale au dépôt** : quand le bagage devient immobile, le
  propriétaire est :
    1. le dernier porteur observé dans la fenêtre ``owner_window_s`` ;
    2. sinon la personne la plus proche en moyenne (en mètres) de la base du
       bagage sur cette même fenêtre, dans ``owner_search_radius_m``.
* **Distance** : entre le point de contact au sol du propriétaire et la base
  du bagage, corrigée de la perspective (``GroundGeometry``).
* Le propriétaire est mémorisé par son identifiant DeepSORT persistant : s'il
  est ré-identifié après une occlusion, l'association est conservée.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .fusion import LuggageObject
from .geometry import GroundGeometry
from .structures import Track, overlap_ratio


class OwnerAssociator:
    def __init__(self, cfg, geometry: GroundGeometry):
        self.cfg = cfg
        self.geo = geometry
        # historique par bagage : (t, person_id, distance_m, is_carrier)
        self.proximity: dict[int, deque] = defaultdict(lambda: deque(maxlen=400))
        self.person_last_seen: dict[int, float] = {}
        self.person_last_foot: dict[int, np.ndarray] = {}

    def _carrier(self, obj: LuggageObject, persons: list[Track]) -> int | None:
        best, best_ov = None, self.cfg.carried_overlap
        for p in persons:
            ov = overlap_ratio(obj.bbox, p.bbox)
            if ov > best_ov:
                best, best_ov = p.track_id, ov
        return best

    def update(self, t: float, objects: list[LuggageObject], persons: list[Track]) -> None:
        for p in persons:
            self.person_last_seen[p.track_id] = t
            self.person_last_foot[p.track_id] = p.foot
        person_by_id = {p.track_id: p for p in persons}

        for obj in objects:
            hist = self.proximity[obj.uid]
            carrier = self._carrier(obj, persons) if not obj.is_static() else None
            obj.carrier_id = carrier
            if obj.visible:
                for p in persons:
                    d = self.geo.distance(p.foot, obj.foot)
                    if d <= self.cfg.owner_search_radius_m * 2 or p.track_id == carrier:
                        hist.append((t, p.track_id, d, p.track_id == carrier))

            # (ré)attribution du propriétaire au moment du dépôt
            if obj.is_static() and (obj.owner_assigned_at is None
                                    or obj.owner_assigned_at < obj.static_since - 0.5):
                owner = self._assign_owner(obj, hist)
                if owner is not None or obj.owner_assigned_at is None:
                    obj.owner_id = owner if owner is not None else obj.owner_id
                    obj.owner_assigned_at = t
            elif not obj.is_static() and carrier is not None:
                # un bagage porté appartient provisoirement à son porteur
                if obj.owner_id is None:
                    obj.owner_id = carrier

            # distance courante au propriétaire
            obj.owner_dist = None
            if obj.owner_id is not None and obj.owner_id in person_by_id:
                obj.owner_dist = self.geo.distance(person_by_id[obj.owner_id].foot, obj.foot)

    def _assign_owner(self, obj: LuggageObject, hist: deque) -> int | None:
        t0 = obj.static_since or 0.0
        window = [h for h in hist if t0 - self.cfg.owner_window_s - 2.0 <= h[0] <= t0 + 1.5]
        carriers = [h for h in window if h[3]]
        if carriers:
            return carriers[-1][1]
        if obj.owner_id is not None and any(h[1] == obj.owner_id for h in window):
            return obj.owner_id
        scores: dict[int, list[float]] = defaultdict(list)
        for _, pid, d, _ in window:
            scores[pid].append(d)
        best, best_d = None, self.cfg.owner_search_radius_m
        for pid, ds in scores.items():
            md = float(np.mean(ds))
            if md < best_d:
                best, best_d = pid, md
        return best

    def owner_seen_recently(self, owner_id: int | None, t: float) -> float | None:
        if owner_id is None or owner_id not in self.person_last_seen:
            return None
        return t - self.person_last_seen[owner_id]
