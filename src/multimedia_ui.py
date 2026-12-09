"""Étape VII — Module multimédia.

* ``Visualizer``        : cadres annotés (vert / orange / rouge), lien
  propriétaire ↔ bagage avec distance en mètres, anneau de compte à rebours,
  zones de 2 m / 3 m projetées au sol, bandeau d'alerte clignotant, HUD et
  mini-carte vue de dessus (si homographie).
* ``PrivacyFilter``     : floutage des passants non impliqués (loi 09-08 / CNDP).
* ``EvidenceRecorder``  : tampon circulaire → clip preuve (N s avant + M s après
  l'alerte), capture JPEG et journal JSONL / CSV.
* ``AlertSound``        : signal sonore (bip système ou WAV généré).
"""
from __future__ import annotations

import csv
import io
import json
import math
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .structures import STATE_COLORS, AlertEvent, LuggageState, Track

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Outils de dessin
# ---------------------------------------------------------------------------
def _text(img, txt, org, scale=0.5, color=(255, 255, 255), thick=1, bg=None, pad=3):
    (w, h), base = cv2.getTextSize(txt, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    if bg is not None:
        cv2.rectangle(img, (x - pad, y - h - pad), (x + w + pad, y + base + pad // 2), bg, -1)
    cv2.putText(img, txt, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return w, h


def _ascii(txt: str) -> str:
    """OpenCV ne sait pas dessiner les accents : translittération simple."""
    table = str.maketrans("éèêëàâäôöûüùîïçÉÈÊÀÂÔÛÎÇ", "eeeeaaaoouuuiicEEEAAOUIC")
    return txt.translate(table)


def _dashed_line(img, p1, p2, color, thick=1, dash=8):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    length = np.linalg.norm(p2 - p1)
    if length < 1:
        return
    n = int(length // dash)
    for i in range(0, n, 2):
        a = p1 + (p2 - p1) * (i / max(n, 1))
        b = p1 + (p2 - p1) * (min(i + 1, n) / max(n, 1))
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, thick, cv2.LINE_AA)


def _corner_box(img, bbox, color, thick=2, frac=0.25):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * lx, cy), color, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * ly), color, thick, cv2.LINE_AA)


def _blend_rect(img, x1, y1, x2, y2, color=(20, 20, 20), alpha=0.6):
    h, w = img.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


# ---------------------------------------------------------------------------
class Visualizer:
    def __init__(self, cfg_alert, geometry, show_minimap: bool = True):
        self.cfg = cfg_alert
        self.geo = geometry
        self.show_minimap = show_minimap

    def draw(self, frame, t, persons: list[Track], objects, stats: dict) -> np.ndarray:
        img = frame.copy()
        owners = {o.owner_id for o in objects if o.owner_id is not None and o.is_static()}
        alerting = any(o.fsm.state == LuggageState.ABANDONED for o in objects)

        # zones au sol (sous les objets)
        # zones 2 m / 3 m projetées au sol, seulement autour des bagages en vigilance
        active = (LuggageState.WARNING, LuggageState.SUSPECT, LuggageState.ABANDONED)
        overlay = img.copy()
        rings = []
        for o in objects:
            if o.is_static() and o.fsm.state in active:
                c, axes_far = self.geo.radius_ellipse(o.foot, self.cfg.far_m)
                _, axes_near = self.geo.radius_ellipse(o.foot, self.cfg.near_m)
                cv2.ellipse(overlay, c, axes_far, 0, 0, 360, (0, 90, 255), -1, cv2.LINE_AA)
                cv2.ellipse(overlay, c, axes_near, 0, 0, 360, (60, 180, 60), -1, cv2.LINE_AA)
                rings.append((c, axes_far, axes_near))
        if rings:
            cv2.addWeighted(overlay, 0.12, img, 0.88, 0, img)
            for c, af, an in rings:
                cv2.ellipse(img, c, af, 0, 0, 360, (0, 120, 255), 1, cv2.LINE_AA)
                cv2.ellipse(img, c, an, 0, 0, 360, (60, 200, 60), 1, cv2.LINE_AA)

        # personnes
        person_by_id = {p.track_id: p for p in persons}
        for p in persons:
            is_owner = p.track_id in owners
            color = (255, 220, 0) if is_owner else (170, 170, 170)
            _corner_box(img, p.bbox, color, 2 if is_owner else 1)
            tag = f"P{p.track_id}" + (" proprietaire" if is_owner else "")
            _text(img, tag, (p.bbox[0] + 2, p.bbox[1] - 4), 0.42, (20, 20, 20), 1, bg=color)

        # bagages
        for o in objects:
            st = o.fsm.state
            color = STATE_COLORS[st]
            x1, y1, x2, y2 = [int(v) for v in o.bbox]
            thick = 3 if st in (LuggageState.ABANDONED, LuggageState.SUSPECT) else 2
            if st == LuggageState.ABANDONED and int(t * 4) % 2 == 0:
                cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), color, 2, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
            label = f"B{o.uid % 10000} {_ascii(st.label_fr)}"
            if not o.visible:
                label += " (occulte)"
            _text(img, label, (x1, y2 + 16), 0.45, (255, 255, 255), 1, bg=color)

            # lien propriétaire ↔ bagage
            if o.owner_id is not None and o.is_static():
                p = person_by_id.get(o.owner_id)
                if p is not None and o.owner_dist is not None:
                    lc = (60, 200, 60) if o.owner_dist <= self.cfg.near_m else (
                        (0, 165, 255) if o.owner_dist <= self.cfg.far_m else (40, 40, 230))
                    _dashed_line(img, o.foot, p.foot, lc, 2)
                    mid = (o.foot + p.foot) / 2
                    _text(img, f"{o.owner_dist:.1f} m", (mid[0], mid[1] - 4), 0.5, (255, 255, 255), 1,
                          bg=lc)
                elif o.fsm.state != LuggageState.CARRIED:
                    _text(img, f"P{o.owner_id} hors champ", (x2 + 8, (y1 + y2) // 2), 0.42,
                          (255, 255, 255), 1, bg=(80, 80, 80))

            # anneau de compte à rebours
            prog = o.fsm.progress(t)
            if prog > 0:
                r = max(14, int((x2 - x1) * 0.35))
                cx, cy = (x1 + x2) // 2, y1 - r - 8
                cv2.circle(img, (cx, cy), r, (40, 40, 40), -1, cv2.LINE_AA)
                cv2.ellipse(img, (cx, cy), (r, r), -90, 0, 360 * prog, color, 4, cv2.LINE_AA)
                rem = o.fsm.countdown(t)
                txt = "!" if rem is None else f"{int(math.ceil(rem))}"
                (tw, th), _ = cv2.getTextSize(txt, FONT, 0.5, 2)
                cv2.putText(img, txt, (cx - tw // 2, cy + th // 2), FONT, 0.5, (255, 255, 255), 2,
                            cv2.LINE_AA)

        if alerting:
            self._alert_banner(img, t, objects)
        self._hud(img, t, stats)
        if self.show_minimap and self.geo.H is not None:
            self._minimap(img, persons, objects)
        return img

    def _alert_banner(self, img, t, objects):
        h, w = img.shape[:2]
        if int(t * 3) % 2 == 0:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (40, 40, 230), 8)
        ids = ", ".join(f"B{o.uid % 10000}" for o in objects if o.fsm.state == LuggageState.ABANDONED)
        _blend_rect(img, 0, h - 44, w, h, (30, 30, 200), 0.75)
        _text(img, f"ALERTE BAGAGE ABANDONNE  -  {ids}  -  verification agent requise",
              (14, h - 15), 0.62, (255, 255, 255), 2)

    def _hud(self, img, t, s):
        lines = [
            f"t = {int(t // 60):02d}:{t % 60:05.2f}   {s.get('fps', 0):.1f} FPS",
            f"Personnes : {s.get('persons', 0)}   Bagages : {s.get('luggage', 0)}",
            f"Suspects : {s.get('suspects', 0)}   Alertes : {s.get('alerts', 0)}",
            f"Distance : {_ascii(self.geo.mode)}",
        ]
        _blend_rect(img, 8, 8, 300, 16 + 20 * len(lines), (15, 15, 15), 0.55)
        for i, line in enumerate(lines):
            _text(img, line, (16, 28 + 20 * i), 0.47, (235, 235, 235), 1)

    def _minimap(self, img, persons, objects, size=180, span_m=20.0):
        h, w = img.shape[:2]
        mm = np.full((size, size, 3), 30, np.uint8)
        pts = [self.geo.to_ground(p.foot) for p in persons] + [self.geo.to_ground(o.foot) for o in objects]
        pts = [p for p in pts if p is not None]
        if not pts:
            return
        origin = np.mean(pts, axis=0)
        k = size / span_m

        def proj(g):
            q = (g - origin) * k + size / 2
            return int(q[0]), int(size - q[1])

        for i in range(0, size, int(k * 2)):
            cv2.line(mm, (i, 0), (i, size), (50, 50, 50), 1)
            cv2.line(mm, (0, i), (size, i), (50, 50, 50), 1)
        for o in objects:
            g = self.geo.to_ground(o.foot)
            c = proj(g)
            cv2.circle(mm, c, int(self.cfg.far_m * k), (0, 90, 200), 1, cv2.LINE_AA)
            cv2.circle(mm, c, int(self.cfg.near_m * k), (60, 160, 60), 1, cv2.LINE_AA)
            cv2.rectangle(mm, (c[0] - 3, c[1] - 3), (c[0] + 3, c[1] + 3), STATE_COLORS[o.fsm.state], -1)
        for p in persons:
            cv2.circle(mm, proj(self.geo.to_ground(p.foot)), 3, (255, 220, 0), -1, cv2.LINE_AA)
        _text(mm, "Vue de dessus", (6, 14), 0.4, (220, 220, 220))
        img[h - size - 54:h - 54, w - size - 10:w - 10] = mm


# ---------------------------------------------------------------------------
class PrivacyFilter:
    """Floute les personnes non impliquées dans un incident (propriétaires épargnés)."""

    def __init__(self, mode: str = "head"):
        self.mode = mode

    def apply(self, img, persons: list[Track], keep_ids: set[int]) -> np.ndarray:
        h, w = img.shape[:2]
        for p in persons:
            if p.track_id in keep_ids:
                continue
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            if self.mode == "head":
                y2 = y1 + max(6, int((y2 - y1) * 0.22))
                pad = int((x2 - x1) * 0.1)
                x1, x2 = x1 + pad, x2 - pad
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            roi = img[y1:y2, x1:x2]
            # pixellisation + flou : irréversible et lisible
            small = cv2.resize(roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)),
                               interpolation=cv2.INTER_LINEAR)
            img[y1:y2, x1:x2] = cv2.GaussianBlur(
                cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (7, 7), 0)
        return img


# ---------------------------------------------------------------------------
_CODECS = ["avc1", "mp4v"]   # H.264 (lisible par le navigateur) si disponible


def _make_writer(path: Path, fps: float, size: tuple[int, int]):
    for fourcc in list(_CODECS):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if wr.isOpened():
            return wr, fourcc
        _CODECS.remove(fourcc)   # on ne retente pas un codec absent (évite les erreurs répétées)
    raise RuntimeError(f"Impossible d'ouvrir un VideoWriter pour {path}")


def _to_h264(path: Path) -> None:
    """Ré-encode en H.264 avec FFmpeg (lecture navigateur) si disponible."""
    if shutil.which("ffmpeg") is None:
        return
    tmp = path.with_name(path.stem + "_h264.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, timeout=120)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)


class _PendingClip:
    def __init__(self, path, writer, fourcc, remaining):
        self.path, self.writer, self.fourcc, self.remaining = path, writer, fourcc, remaining


class EvidenceRecorder:
    def __init__(self, out_dir: str | Path, fps: float, pre_s: float, post_s: float):
        self.out = Path(out_dir)
        self.clips_dir = self.out / "clips_preuves"
        self.logs_dir = self.out / "logs_alertes"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.buffer: deque = deque(maxlen=max(1, int(pre_s * fps)))
        self.post_frames = int(post_s * fps)
        self.pending: list[_PendingClip] = []
        self.session = time.strftime("%Y%m%d_%H%M%S")
        self.jsonl = self.logs_dir / f"alertes_{self.session}.jsonl"
        self.csv = self.logs_dir / f"alertes_{self.session}.csv"
        self.events: list[AlertEvent] = []

    def push(self, frame: np.ndarray) -> None:
        self.buffer.append(frame)
        for clip in list(self.pending):
            clip.writer.write(frame)
            clip.remaining -= 1
            if clip.remaining <= 0:
                self._finish(clip)

    def _finish(self, clip: _PendingClip) -> None:
        clip.writer.release()
        self.pending.remove(clip)
        if clip.fourcc != "avc1":
            threading.Thread(target=_to_h264, args=(clip.path,), daemon=True).start()

    def trigger(self, event: AlertEvent, frame: np.ndarray, record_clip: bool = True) -> AlertEvent:
        stamp = f"{event.kind.lower()}_B{event.luggage_id % 10000}_{event.frame_idx:06d}"
        snap = self.clips_dir / f"{self.session}_{stamp}.jpg"
        cv2.imwrite(str(snap), frame)
        event.snapshot = str(snap)
        if record_clip and self.buffer:
            path = self.clips_dir / f"{self.session}_{stamp}.mp4"
            h, w = self.buffer[0].shape[:2]
            writer, fourcc = _make_writer(path, self.fps, (w, h))
            for f in self.buffer:
                writer.write(f)
            self.pending.append(_PendingClip(path, writer, fourcc, self.post_frames))
            event.clip = str(path)
        self._log(event)
        self.events.append(event)
        return event

    def log_only(self, event: AlertEvent) -> None:
        self._log(event)
        self.events.append(event)

    def _log(self, event: AlertEvent) -> None:
        row = asdict(event)
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        new = not self.csv.exists()
        with self.csv.open("a", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh, delimiter=";")
            if new:
                wr.writerow(["type", "bagage", "proprietaire", "t_video_s", "image", "distance_m",
                             "message", "capture", "clip"])
            wr.writerow([event.kind, event.luggage_id % 10000, event.owner_id, f"{event.t:.2f}",
                         event.frame_idx,
                         "" if event.distance_m is None else f"{event.distance_m:.2f}",
                         event.message, event.snapshot or "", event.clip or ""])

    def close(self) -> None:
        for clip in list(self.pending):
            self._finish(clip)


# ---------------------------------------------------------------------------
class AlertSound:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last = 0.0

    def play(self, kind: str = "ABANDON") -> None:
        if not self.enabled or time.time() - self._last < 2.0:
            return
        self._last = time.time()
        threading.Thread(target=self._beep, args=(kind,), daemon=True).start()

    @staticmethod
    def _beep(kind: str) -> None:
        try:
            if sys.platform.startswith("win"):
                import winsound
                seq = [(1200, 180), (900, 180)] * 3 if kind == "ABANDON" else [(700, 150)]
                for f, d in seq:
                    winsound.Beep(f, d)
            else:
                print("\a", end="", flush=True)
        except Exception:
            pass

    @staticmethod
    def wav_bytes(kind: str = "ABANDON", sr: int = 22050) -> bytes:
        """Sirène deux tons générée (pour le tableau de bord Streamlit)."""
        seq = [(1200, 0.18), (900, 0.18)] * 3 if kind == "ABANDON" else [(700, 0.15)]
        parts = []
        for f, d in seq:
            tt = np.linspace(0, d, int(sr * d), endpoint=False)
            env = np.minimum(1, np.minimum(tt, d - tt) * 40)
            parts.append(0.5 * env * np.sin(2 * np.pi * f * tt))
        sig = (np.concatenate(parts) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sig.tobytes())
        return buf.getvalue()
