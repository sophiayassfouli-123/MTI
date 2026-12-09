"""Tests unitaires de la logique décisionnelle (sans vidéo ni GPU).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.abandoned_fsm import AbandonFSM  # noqa: E402
from src.config import Config  # noqa: E402
from src.geometry import GroundGeometry  # noqa: E402
from src.mog2_detector import DualMOG2  # noqa: E402
from src.structures import LuggageState as S  # noqa: E402

ALERT = Config.wrap({"near_m": 2.0, "far_m": 3.0, "abandon_s": 30.0, "owner_lost_grace_s": 1.5,
                     "recovered_hold_s": 3.0, "theft_alert": True, "reset_hold_s": 0.5})


def run(fsm, dists, dt=0.1, t0=0.0, carrier=None, static=True, owner=1):
    events, t = [], t0
    for d in dists:
        events += fsm.update(t, is_static=static, confirmed=True, owner_id=owner,
                             owner_dist=d, owner_absent_for=0.0 if d is not None else 99,
                             carrier_id=carrier)
        t += dt
    return events, t


def test_owner_near_no_alert():
    fsm = AbandonFSM(ALERT)
    ev, _ = run(fsm, [1.0] * 600)
    assert "ABANDON" not in ev and fsm.state == S.DEPOSITED


def test_warning_zone():
    fsm = AbandonFSM(ALERT)
    run(fsm, [2.5] * 50)
    assert fsm.state == S.WARNING and fsm.far_since is None


def test_abandon_after_30s():
    fsm = AbandonFSM(ALERT)
    ev, t = run(fsm, [5.0] * 299)          # 29,9 s
    assert "ABANDON" not in ev and fsm.state == S.SUSPECT
    ev, _ = run(fsm, [5.0] * 5, t0=t)
    assert "ABANDON" in ev and fsm.state == S.ABANDONED


def test_owner_out_of_view_counts_as_far():
    fsm = AbandonFSM(ALERT)
    ev, _ = run(fsm, [None] * 320)
    assert "ABANDON" in ev


def test_return_resets_countdown():
    fsm = AbandonFSM(ALERT)
    _, t = run(fsm, [5.0] * 200)            # 20 s loin
    _, t = run(fsm, [1.0] * 10, t0=t)       # revient 1 s
    assert fsm.far_since is None and fsm.state == S.DEPOSITED
    ev, _ = run(fsm, [5.0] * 200, t0=t)     # repart 20 s : pas encore 30 s
    assert "ABANDON" not in ev


def test_middle_zone_keeps_counting():
    fsm = AbandonFSM(ALERT)
    _, t = run(fsm, [5.0] * 150)
    ev, _ = run(fsm, [2.5] * 160, t0=t)     # 2–3 m : le chronomètre continue
    assert "ABANDON" in ev


def test_brief_flicker_does_not_reset():
    fsm = AbandonFSM(ALERT)
    _, t = run(fsm, [5.0] * 150)
    _, t = run(fsm, [1.5] * 2, t0=t)        # 0,2 s < reset_hold_s
    assert fsm.far_since is not None


def test_theft_and_recovery():
    fsm = AbandonFSM(ALERT)
    run(fsm, [5.0] * 320)
    ev, _ = run(fsm, [5.0], static=False, carrier=7, t0=40)
    assert "THEFT" in ev and fsm.state == S.THEFT
    fsm2 = AbandonFSM(ALERT)
    run(fsm2, [5.0] * 320)
    ev, _ = run(fsm2, [0.3], static=False, carrier=1, t0=40)
    assert "RECOVERED" in ev and fsm2.state == S.RECOVERED


def test_geometry_learns_perspective():
    cfg = Config.wrap({"homography": None, "person_height_m": 1.7, "default_px_per_m": 60})
    geo = GroundGeometry(cfg, 540)
    rng = np.random.default_rng(0)
    for _ in range(200):             # h(y) = 0.5*y - 20 (+bruit)
        y = rng.uniform(250, 520)
        h = 0.5 * y - 20 + rng.normal(0, 2)
        geo.observe_person(np.array([100, y - h, 100 + h / 3, y]))
    a, b = geo.coef
    assert abs(a - 0.5) < 0.05 and abs(b + 20) < 10
    # 1 m horizontal près de la caméra = plus de pixels que loin
    assert geo.px_per_m(500) > geo.px_per_m(300)


def test_dual_mog2_finds_dropped_object():
    cfg = Config.wrap({"scale": 1.0, "long_absorb_s": 600, "short_absorb_s": 1.0, "var_threshold": 16,
                       "static_confirm_s": 1.0, "evidence_decay": 2, "morph_open": 3, "morph_close": 5,
                       "min_blob_area": 50, "max_blob_area_ratio": 0.5})
    fps = 10
    mog = DualMOG2(cfg, fps)
    rng = np.random.default_rng(0)
    bg = np.full((120, 160, 3), 120, np.uint8)
    blobs = []
    for i in range(120):
        f = np.clip(bg + rng.normal(0, 2, bg.shape), 0, 255).astype(np.uint8)
        if i >= 40:   # objet posé à i = 40
            f[60:90, 70:100] = (30, 30, 200)
        blobs = mog.update(f)
    assert len(blobs) == 1
    x1, y1, x2, y2 = blobs[0].bbox
    assert 60 <= x1 + 5 and x2 - 5 <= 105 and 55 <= y1 + 5 and y2 - 5 <= 95
