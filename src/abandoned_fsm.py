"""Étape VI — Logique d'alerte et automate d'états (PETS 2006).

Cycle : Porté → Déposé → (Avertissement) → Suspect → Abandonné → Récupéré

=====================================  ==========================================
Situation observée                     État / réaction
=====================================  ==========================================
propriétaire ≤ near_m (2 m)            DEPOSE (surveillé) — compteur remis à zéro
near_m < d ≤ far_m (2–3 m)             AVERTISSEMENT — cadre orange
                                       (si le compte à rebours tourne : il continue)
d > far_m depuis ≤ abandon_s (30 s)    SUSPECT — chronomètre actif
d > far_m depuis > abandon_s           ABANDONNE — cadre rouge, alerte, clip preuve
propriétaire hors champ                considéré comme éloigné (après un délai de grâce)
bagage repris par le propriétaire      RECUPERE
bagage emporté par un tiers            RETIRE_PAR_TIERS (alerte vol, optionnelle)
=====================================  ==========================================

Hystérésis anti-clignotement : la remise à zéro exige que le propriétaire reste
≤ near_m pendant ``reset_hold_s`` ; la zone 2–3 m ne relance ni n'arrête le
chronomètre ; une absence de détection inférieure à ``owner_lost_grace_s``
conserve la dernière distance connue.
"""
from __future__ import annotations

import math

from .structures import LuggageState as S


class AbandonFSM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state = S.CARRIED
        self.far_since: float | None = None
        self.near_since: float | None = None
        self.alert_fired = False
        self.last_dist: float | None = None
        self.last_dist_t: float | None = None
        self.state_since = 0.0
        self.recovered_at: float | None = None
        self.elapsed = 0.0          # durée d'éloignement courante (s)

    def countdown(self, t: float) -> float | None:
        """Secondes restantes avant l'alerte (None si le chronomètre est arrêté)."""
        if self.far_since is None or self.alert_fired:
            return None
        return max(0.0, self.cfg.abandon_s - (t - self.far_since))

    def progress(self, t: float) -> float:
        if self.alert_fired:
            return 1.0
        if self.far_since is None:
            return 0.0
        return min(1.0, (t - self.far_since) / self.cfg.abandon_s)

    def _set(self, state: S, t: float) -> None:
        if state != self.state:
            self.state = state
            self.state_since = t

    # ------------------------------------------------------------------
    def update(self, t: float, *, is_static: bool, confirmed: bool, owner_id: int | None,
               owner_dist: float | None, owner_absent_for: float | None,
               carrier_id: int | None) -> list[str]:
        """Fait avancer l'automate ; renvoie la liste des événements émis."""
        events: list[str] = []
        self.elapsed = 0.0 if self.far_since is None else t - self.far_since

        # ---- le bagage bouge : porté / repris / emporté -----------------
        if not is_static:
            was_left = self.state in (S.DEPOSITED, S.WARNING, S.SUSPECT, S.ABANDONED)
            if was_left and carrier_id is None:
                # légère instabilité ou occlusion sans porteur : on ne relâche
                # pas la vigilance (le chronomètre continue)
                return events
            if was_left and carrier_id is not None:
                if owner_id is None or carrier_id == owner_id:
                    if self.alert_fired or self.state == S.SUSPECT:
                        events.append("RECOVERED")
                    self._set(S.RECOVERED, t)
                    self.recovered_at = t
                elif self.cfg.get("theft_alert", True):
                    events.append("THEFT")
                    self._set(S.THEFT, t)
            elif self.state in (S.RECOVERED, S.THEFT):
                if t - self.state_since > self.cfg.recovered_hold_s:
                    self._set(S.CARRIED, t)
            else:
                self._set(S.CARRIED, t)
            self.far_since = None
            self.near_since = None
            self.alert_fired = False
            return events

        # ---- le bagage est immobile : distance effective au propriétaire --
        if owner_dist is not None:
            dist = owner_dist
            self.last_dist, self.last_dist_t = owner_dist, t
        elif (owner_id is not None and self.last_dist is not None and owner_absent_for is not None
              and owner_absent_for <= self.cfg.owner_lost_grace_s):
            dist = self.last_dist                    # courte occlusion : on garde la valeur
        else:
            dist = math.inf                          # hors champ / pas de propriétaire

        near, far = self.cfg.near_m, self.cfg.far_m
        hold = self.cfg.get("reset_hold_s", 0.5)

        if dist <= near:
            self.near_since = self.near_since if self.near_since is not None else t
            if t - self.near_since >= hold or self.far_since is None:
                if self.alert_fired:
                    events.append("OWNER_RETURNED")
                self.far_since = None
                self.alert_fired = False
                self._set(S.DEPOSITED, t)
        else:
            self.near_since = None
            if dist > far:
                if self.far_since is None:
                    self.far_since = t
                    events.append("COUNTDOWN_START")
            # zone 2–3 m : le chronomètre continue s'il tourne déjà
            if self.alert_fired:
                self._set(S.ABANDONED, t)
            elif self.far_since is not None:
                self._set(S.SUSPECT, t)
            else:
                self._set(S.WARNING, t)

        if (self.far_since is not None and not self.alert_fired and confirmed
                and t - self.far_since >= self.cfg.abandon_s):
            self.alert_fired = True
            self._set(S.ABANDONED, t)
            events.append("ABANDON")

        self.elapsed = 0.0 if self.far_since is None else t - self.far_since
        return events
