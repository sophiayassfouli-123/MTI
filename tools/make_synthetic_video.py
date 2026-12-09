"""Génère une scène de gare synthétique + vérité terrain pour tester le pipeline.

La caméra est un modèle sténopé réel (hauteur 3,5 m, plongée) : la perspective,
la taille apparente des personnes et l'homographie sol sont donc exactes, ce
qui permet de valider la mesure de distance en mètres.

Scénarios joués (60 s, 25 FPS) :
  A  (rouge)  dépose une valise puis quitte le champ        → ALERTE ABANDON attendue
  B  (bleu)   dépose un sac à dos et reste à côté (< 2 m)   → aucune alerte, puis récupéré
  C  (vert)   s'éloigne de 4 m puis revient avant 30 s      → compte à rebours réinitialisé
  D, E        passants (D occulte la valise A)               → test d'occlusion
  F  (violet) emporte la valise abandonnée de A              → alerte « retiré par un tiers »

Sorties : <out>.mp4 et <out>.json (détections par image, homographie, alertes attendues).

    python tools/make_synthetic_video.py --out data/videos_test/demo_synthetique.mp4
"""
from __future__ import annotations

import argparse
import sys
import json
from dataclasses import dataclass, field
from pathlib import Path

# console Windows : forcer l'UTF-8 (accents, flèches)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

import cv2
import numpy as np

W, H = 960, 540
FPS = 25
F = 520.0            # focale (px)
CX, V0 = W / 2, 150  # centre optique horizontal, ligne d'horizon
CAM_H = 3.5          # hauteur caméra (m)


def project(X: float, Z: float, Y: float = 0.0) -> tuple[float, float]:
    """Point 3D (X latéral, Y hauteur, Z profondeur) → pixel."""
    return CX + F * X / Z, V0 + F * (CAM_H - Y) / Z


def ground_homography() -> list:
    """Homographie image → sol (X, Z) en mètres, calculée sur 4 points."""
    world = np.array([[-3, 6], [3, 6], [-3, 20], [3, 20]], np.float32)
    img = np.array([project(x, z) for x, z in world], np.float32)
    Hm, _ = cv2.findHomography(img, world)
    return Hm.tolist()


def interp(waypoints, t):
    """waypoints = [(t, X, Z), ...] → position (X, Z) au temps t (None hors plage)."""
    if t < waypoints[0][0] or t > waypoints[-1][0]:
        return None
    for (t0, x0, z0), (t1, x1, z1) in zip(waypoints, waypoints[1:]):
        if t0 <= t <= t1:
            a = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            return x0 + a * (x1 - x0), z0 + a * (z1 - z0)
    return waypoints[-1][1:]


@dataclass
class Actor:
    name: str
    color: tuple
    path: list
    height: float = 1.72
    width: float = 0.5


@dataclass
class Bag:
    name: str
    cls: str
    color: tuple
    size: tuple                   # (largeur, hauteur) en m
    # intervalles (t0, t1, porteur) — hors intervalles : posé à drop_pos
    carried: list = field(default_factory=list)
    drop_pos: dict = field(default_factory=dict)   # t_dépôt → (X, Z)


def scenario():
    actors = [
        Actor("A", (40, 40, 200), [(1, -5.5, 9), (6, -1.0, 9), (6.8, -1.0, 9), (14, 4.5, 13), (17, 7.5, 14)]),
        Actor("B", (200, 90, 30), [(3, 6.0, 7), (8, 2.6, 6.6), (12, 3.0, 6.9), (18, 2.4, 7.2), (26, 3.1, 6.5),
                                   (34, 2.5, 6.9), (42, 3.0, 7.1), (50, 2.7, 6.8), (51, 2.7, 6.8),
                                   (57, 6.5, 6.0)]),
        Actor("C", (40, 160, 40), [(9, -6.0, 15), (15, -3.0, 14.5), (15.8, -3.0, 14.5), (19, 1.2, 15.5),
                                   (33, 1.4, 15.3), (36, -2.7, 14.6), (44, -2.9, 14.4), (45, -2.9, 14.4),
                                   (51, -7.0, 16)]),
        Actor("D", (120, 120, 120), [(22, 4.5, 8.2), (30, -5.5, 8.8)]),
        Actor("E", (60, 140, 200), [(5, -4.0, 20), (25, 4.0, 18)]),
        Actor("F", (160, 40, 160), [(48, -5.5, 10), (54, -1.3, 9.3), (54.6, -1.3, 9.3), (60, 5.5, 11)]),
    ]
    bags = [
        Bag("A", "suitcase", (30, 30, 30), (0.45, 0.65), carried=[(1, 6.0, "A"), (54.6, 60, "F")],
            drop_pos={6.0: (-0.7, 9.0)}),
        Bag("B", "backpack", (20, 110, 160), (0.35, 0.45), carried=[(3, 8.0, "B"), (51, 57, "B")],
            drop_pos={8.0: (2.9, 6.5)}),
        Bag("C", "handbag", (90, 50, 140), (0.35, 0.30), carried=[(9, 15.0, "C"), (45, 51, "C")],
            drop_pos={15.0: (-2.7, 14.4)}),
    ]
    return actors, bags


def person_box(X, Z, h, w):
    u, v = project(X, Z)
    ph = F * h / Z
    pw = F * w / Z
    return np.array([u - pw / 2, v - ph, u + pw / 2, v], np.float32)


def draw_background(seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):  # mur + sol
        if y < V0 + F * CAM_H / 40:
            c = 150 + 40 * y / H
            img[y] = (c * 0.95, c * 0.93, c * 0.85)
        else:
            c = 120 + 70 * y / H
            img[y] = (c * 0.8, c * 0.85, c * 0.9)
    horizon_floor = int(V0 + F * CAM_H / 40)
    # carrelage en perspective
    for z in np.arange(5, 41, 1.5):
        y = int(project(0, z)[1])
        cv2.line(img, (0, y), (W, y), (110, 115, 120), 1, cv2.LINE_AA)
    for x in np.arange(-20, 21, 1.5):
        p1 = tuple(int(v) for v in project(x, 4.5))
        p2 = tuple(int(v) for v in project(x, 40))
        cv2.line(img, p1, p2, (110, 115, 120), 1, cv2.LINE_AA)
    # décor fixe : piliers, panneau d'affichage, banc
    for X in (-4.5, 4.5):
        a, b = project(X - 0.3, 18, 5.0), project(X + 0.3, 18, 0)
        cv2.rectangle(img, (int(a[0]), 0), (int(b[0]), int(b[1])), (175, 170, 160), -1)
        cv2.rectangle(img, (int(a[0]), 0), (int(b[0]), int(b[1])), (140, 135, 125), 2)
    cv2.rectangle(img, (380, 40), (580, 90), (40, 30, 20), -1)
    cv2.putText(img, "DEPARTS  10:42  RABAT", (392, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    a, b = project(-6.5, 11, 0.5), project(-4.5, 11, 0)
    cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (60, 80, 110), -1)
    cv2.line(img, (0, horizon_floor), (W, horizon_floor), (100, 100, 100), 2)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def draw_person(img, X, Z, actor: Actor, t):
    box = person_box(X, Z, actor.height, actor.width)
    x1, y1, x2, y2 = box
    ph, pw = y2 - y1, x2 - x1
    u = (x1 + x2) / 2
    # ombre portée au sol (teste la suppression des ombres de MOG2)
    sh = img.copy()
    cv2.ellipse(sh, (int(u + pw * 0.4), int(y2)), (int(pw * 0.9), int(pw * 0.25)), 0, 0, 360, (40, 40, 40), -1)
    cv2.addWeighted(sh, 0.35, img, 0.65, 0, img)
    phase = np.sin(t * 7 + hash(actor.name) % 7)
    leg_w = max(2, int(pw * 0.28))
    for side, off in ((-1, phase), (1, -phase)):
        lx = int(u + side * pw * 0.18 + off * pw * 0.12)
        cv2.rectangle(img, (lx - leg_w // 2, int(y1 + ph * 0.55)), (lx + leg_w // 2, int(y2)), (50, 45, 40), -1)
    cv2.rectangle(img, (int(x1), int(y1 + ph * 0.17)), (int(x2), int(y1 + ph * 0.58)), actor.color, -1)
    cv2.circle(img, (int(u), int(y1 + ph * 0.09)), max(2, int(ph * 0.09)), (140, 170, 210), -1, cv2.LINE_AA)
    return box


def bag_box(bag: Bag, X, Z, lifted=0.0):
    u, v = project(X, Z, lifted)
    bw, bh = F * bag.size[0] / Z, F * bag.size[1] / Z
    return np.array([u - bw / 2, v - bh, u + bw / 2, v], np.float32)


def draw_bag(img, bag: Bag, box):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), bag.color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), tuple(min(255, c + 60) for c in bag.color), 1)
    hx = (x1 + x2) // 2
    hw = max(2, (x2 - x1) // 4)
    cv2.rectangle(img, (hx - hw, y1 - max(2, (y2 - y1) // 6)), (hx + hw, y1), (20, 20, 20), 1)


def overlap_frac(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def in_frame(box):
    return box[2] > 5 and box[0] < W - 5 and box[3] > 5 and box[1] < H - 5


def clip_box(box):
    return [float(np.clip(box[0], 0, W - 1)), float(np.clip(box[1], 0, H - 1)),
            float(np.clip(box[2], 0, W - 1)), float(np.clip(box[3], 0, H - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/videos_test/demo_synthetique.mp4")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--abandon-s", type=float, default=30.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    actors, bags = scenario()
    actor_by = {a.name: a for a in actors}
    bg = draw_background()
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(1)
    frames_gt: dict[str, list] = {}
    owner_far_since: dict[str, float] = {}

    n = int(args.duration * FPS)
    for i in range(n):
        t = i / FPS
        # éclairage qui varie lentement + bruit capteur
        gain = 1.0 + 0.04 * np.sin(2 * np.pi * t / 20)
        img = np.clip(bg.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        drawables = []   # (Z, kind, obj, X)
        positions = {}
        for a in actors:
            p = interp(a.path, t)
            if p is not None:
                positions[a.name] = p
                drawables.append((p[1], "person", a, p[0]))

        bag_states = {}
        for b in bags:
            carrier = next((c for t0, t1, c in b.carried if t0 <= t <= t1), None)
            if carrier is not None and carrier in positions:
                X, Z = positions[carrier]
                bag_states[b.name] = ("carried", X + 0.25, Z - 0.05, carrier)
                drawables.append((Z - 0.05, "bag_carried", b, X + 0.25))
            else:
                drops = [tt for tt in b.drop_pos if tt <= t]
                if not drops:
                    continue
                # emporté après le dernier dépôt → n'est plus dans la scène
                if any(max(drops) < t0 <= t for t0, _, _ in b.carried):
                    continue
                X, Z = b.drop_pos[max(drops)]
                bag_states[b.name] = ("static", X, Z, None)
                drawables.append((Z, "bag", b, X))

        drawables.sort(key=lambda d: -d[0])   # peintre : du plus loin au plus proche
        gt = []
        boxes_drawn = []
        for Z, kind, obj, X in drawables:
            if kind == "person":
                box = draw_person(img, X, Z, obj, t)
                boxes_drawn.append((box, "person", obj.name))
            else:
                box = bag_box(obj, X, Z, 0.35 if kind == "bag_carried" else 0.0)
                draw_bag(img, obj, box)
                boxes_drawn.append((box, obj.cls, obj.name))
        # vérité terrain avec gestion des occlusions (objet caché à > 55 % → manqué)
        for k, (box, cls, name) in enumerate(boxes_drawn):
            if not in_frame(box):
                continue
            occluded = max([overlap_frac(box, b2) for b2, c2, _ in boxes_drawn[k + 1:] if c2 == "person"] + [0])
            if cls != "person" and occluded > 0.55:
                continue
            gt.append({"bbox": clip_box(box), "cls": cls, "id": name})
        frames_gt[str(i)] = gt

        # alertes attendues : propriétaire > 3 m (ou hors champ) depuis 30 s
        for b in bags:
            st = bag_states.get(b.name)
            if st and st[0] == "static":
                owner = b.name
                if owner in positions:
                    ox, oz = positions[owner]
                    far = np.hypot(ox - st[1], oz - st[2]) > 3.0
                    vis = in_frame(person_box(ox, oz, 1.72, 0.5))
                    far = far or not vis
                else:
                    far = True
                if far:
                    owner_far_since.setdefault(b.name, t)
                elif np.hypot(ox - st[1], oz - st[2]) <= 2.0:
                    owner_far_since.pop(b.name, None)

        noisy = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape).astype(np.int16), 0, 255)
        writer.write(noisy.astype(np.uint8))

        if i % (FPS * 10) == 0:
            print(f"  {t:5.1f} s / {args.duration:.0f} s")

    writer.release()
    expected = []
    for name, t0 in owner_far_since.items():
        if t0 + args.abandon_s < args.duration:
            expected.append({"kind": "ABANDON", "bag": name, "t": round(t0 + args.abandon_s, 2)})
    for b in bags:
        for t0, _, c in b.carried:
            if c != b.name and t0 < args.duration:
                expected.append({"kind": "THEFT", "bag": b.name, "t": round(t0, 2)})
    meta = {
        "fps": FPS, "width": W, "height": H,
        "homography": ground_homography(),
        "expected_alerts": expected,
        "frames": frames_gt,
    }
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"Vidéo : {out}\nVérité terrain : {out.with_suffix('.json')}\nAlertes attendues : {expected}")


if __name__ == "__main__":
    main()
