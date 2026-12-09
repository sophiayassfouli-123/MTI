"""Tableau de bord multimédia temps réel (Streamlit).

    streamlit run app.py
"""
from __future__ import annotations

import base64
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parent
for _s in (sys.stdout, sys.stderr):  # console Windows cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.multimedia_ui import AlertSound  # noqa: E402
from src.pipeline import AbandonedLuggagePipeline, open_source  # noqa: E402
from src.structures import LuggageState  # noqa: E402

st.set_page_config(page_title="Bagages abandonnés — ENSA Kénitra", page_icon="🧳", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem;}
.alert-card {background:#3a0d0d;border-left:6px solid #e53935;padding:.6rem .8rem;border-radius:6px;margin-bottom:.5rem;}
.info-card  {background:#0d2a3a;border-left:6px solid #29b6f6;padding:.6rem .8rem;border-radius:6px;margin-bottom:.5rem;}
.ok-card    {background:#0d3a1a;border-left:6px solid #43a047;padding:.6rem .8rem;border-radius:6px;margin-bottom:.5rem;}
.state-pill {display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:.85rem;margin:2px;}
</style>
""", unsafe_allow_html=True)

PILL = {
    LuggageState.CARRIED: "#9e9e9e", LuggageState.DEPOSITED: "#43a047", LuggageState.WARNING: "#fb8c00",
    LuggageState.SUSPECT: "#f4511e", LuggageState.ABANDONED: "#e53935", LuggageState.RECOVERED: "#1e88e5",
    LuggageState.THEFT: "#8e24aa",
}

st.title("🧳 Détection des bagages abandonnés")
st.caption("Dual-MOG2 · YOLOv8 · DeepSORT — ENSA Kénitra, Projet Multimédia et Traitement d'Image (sujet n° 11)")

# ---------------------------------------------------------------- barre latérale
cfg = load_config(ROOT / "config.yaml")
with st.sidebar:
    st.header("📹 Source")
    videos = sorted((p for p in (ROOT / "data").rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")),
                    key=lambda p: (not p.with_suffix(".json").exists(), str(p)))  # démo annotée en premier
    mode = st.radio("Type", ["Vidéo du projet", "Téléverser", "Webcam"], horizontal=True)
    source = None
    if mode == "Vidéo du projet":
        if videos:
            choice = st.selectbox("Séquence", videos, format_func=lambda p: str(p.relative_to(ROOT)))
            source = str(choice)
        else:
            st.info("Aucune vidéo dans data/. Lancez tools/make_synthetic_video.py.")
    elif mode == "Téléverser":
        up = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv"])
        if up is not None:
            tmp = Path(tempfile.gettempdir()) / up.name
            tmp.write_bytes(up.getbuffer())
            source = str(tmp)
    else:
        source = str(st.number_input("Index webcam", 0, 10, 0))

    has_gt = source is not None and Path(source).with_suffix(".json").exists()
    yolo_ok = importlib.util.find_spec("ultralytics") is not None
    det_opts = (["yolo"] if yolo_ok else []) + (["mock"] if has_gt else [])
    if not det_opts:
        st.error("YOLOv8 n'est pas installé (`pip install ultralytics`) : seule la vidéo "
                 "de démo est analysable, avec le détecteur *mock*.")
    elif not yolo_ok:
        st.info("YOLOv8 non installé : détecteur *mock* utilisé (vérité terrain de la démo).")
    detector = st.selectbox("Détecteur", det_opts or ["yolo"],
                            help="mock = vérité terrain de la vidéo synthétique (sans GPU)")
    tracker = st.selectbox("Tracker", ["deepsort", "simple"])

    st.header("⚖️ Règle d'alerte")
    near = st.slider("Distance « surveillé » (m)", 0.5, 5.0, float(cfg.alert.near_m), 0.1)
    far = st.slider("Distance « éloigné » (m)", near, 8.0, max(near, float(cfg.alert.far_m)), 0.1)
    abandon = st.slider("Durée avant alerte (s)", 5, 120, int(cfg.alert.abandon_s))

    st.header("🔒 Multimédia & vie privée")
    blur = st.toggle("Flouter les passants (loi 09-08 / CNDP)", value=bool(cfg.multimedia.privacy_blur))
    blur_mode = st.radio("Floutage", ["head", "body"], horizontal=True,
                         format_func=lambda m: "Visage" if m == "head" else "Corps entier")
    sound = st.toggle("Alerte sonore", value=True)
    show_mog = st.toggle("Afficher les masques Dual-MOG2", value=False)
    use_homo = st.toggle("Utiliser l'homographie de la vidéo (si fournie)", value=True)
    speed = st.select_slider("Vitesse de lecture", ["temps réel", "max"], value="max")
    run = st.button("▶ Lancer l'analyse", type="primary", width="stretch", disabled=source is None)

# ---------------------------------------------------------------- mise en page
col_video, col_side = st.columns([3, 1.25])
with col_video:
    frame_slot = st.empty()
    mog_slot = st.empty()
    progress = st.progress(0.0, text="En attente")
with col_side:
    m1, m2 = st.columns(2)
    k_fps, k_persons = m1.empty(), m2.empty()
    k_lug, k_alerts = m1.empty(), m2.empty()
    st.subheader("Bagages suivis")
    states_slot = st.empty()
    st.subheader("Journal d'événements")
    feed_slot = st.container(height=360)
sound_slot = st.empty()
evidence_area = st.container()


def render_states(objects, t):
    if not objects:
        return "<i>aucun bagage</i>"
    rows = []
    for o in sorted(objects, key=lambda o: o.uid):
        s = o.fsm.state
        rem = o.fsm.countdown(t)
        extra = f" · ⏱ {rem:4.1f} s" if rem is not None else ""
        dist = f" · {o.owner_dist:.1f} m" if o.owner_dist is not None else ""
        owner = f"P{o.owner_id}" if o.owner_id is not None else "?"
        rows.append(f"<span class='state-pill' style='background:{PILL[s]}'>B{o.uid % 10000} "
                    f"{s.label_fr}</span> <small>propriétaire {owner}{dist}{extra}</small>")
    return "<br>".join(rows)


def play_sound():
    b64 = base64.b64encode(AlertSound.wav_bytes()).decode()
    sound_slot.markdown(f"<audio autoplay><source src='data:audio/wav;base64,{b64}' type='audio/wav'></audio>",
                        unsafe_allow_html=True)


if run and source is not None:
    ov = {
        "detector": {"backend": detector},
        "tracker": {"backend": tracker},
        "alert": {"near_m": near, "far_m": far, "abandon_s": float(abandon)},
        "multimedia": {"privacy_blur": blur, "privacy_mode": blur_mode, "sound": False, "display": False},
    }
    gt_path = Path(source).with_suffix(".json")
    if use_homo and gt_path.exists():
        meta = json.loads(gt_path.read_text(encoding="utf-8"))
        if meta.get("homography"):
            ov["geometry"] = {"homography": meta["homography"]}
    run_cfg = load_config(ROOT / "config.yaml", ov)
    run_cfg.multimedia.output_dir = str(ROOT / run_cfg.multimedia.output_dir)

    cap, live = open_source(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or run_cfg.video.fps_fallback
    if fps <= 1 or fps > 120:
        fps = run_cfg.video.fps_fallback
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    with st.spinner("Chargement des modèles…"):
        pipe = AbandonedLuggagePipeline(run_cfg, fps, frame.shape[:2], source=source)
    feed_html: list[str] = []
    idx, t0 = 0, time.time()
    stride = max(1, int(run_cfg.video.frame_stride))
    try:
        while ok:
            if idx % stride == 0:
                t = (time.time() - t0) if live else idx / fps
                res = pipe.process(frame, idx, t)
                frame_slot.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width="stretch")
                if show_mog and pipe.mog is not None:
                    dbg = pipe.mog.debug_view((res.annotated.shape[1], res.annotated.shape[0] // 3))
                    mog_slot.image(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB), width="stretch")
                s = res.stats
                k_fps.metric("FPS", f"{s['fps']:.1f}")
                k_persons.metric("Personnes", s["persons"])
                k_lug.metric("Bagages", s["luggage"])
                k_alerts.metric("🚨 Alertes", s["alerts"])
                states_slot.markdown(render_states(res.objects, t), unsafe_allow_html=True)
                for ev in res.events:
                    if ev.kind == "COUNTDOWN_START":
                        css, icon = "info-card", "⏱"
                    elif ev.kind in ("ABANDON", "THEFT"):
                        css, icon = "alert-card", "🚨"
                        if sound:
                            play_sound()
                    else:
                        css, icon = "ok-card", "✅"
                    feed_html.insert(0, f"<div class='{css}'>{icon} <b>{ev.kind}</b> — B{ev.luggage_id % 10000}"
                                        f" · t = {ev.t:.1f} s<br><small>{ev.message}</small></div>")
                    feed_slot.markdown("".join(feed_html[:30]), unsafe_allow_html=True)
                if total:
                    progress.progress(min(1.0, idx / total), text=f"Image {idx}/{total} — t = {t:.1f} s")
                if speed == "temps réel" and not live:
                    lag = t - (time.time() - t0)
                    if lag > 0:
                        time.sleep(lag)
            idx += 1
            ok, frame = cap.read()
    finally:
        cap.release()
        pipe.close()
    progress.progress(1.0, text="Analyse terminée")

    alerts = [e for e in pipe.all_events if e.kind in ("ABANDON", "THEFT")]
    with evidence_area:
        st.subheader(f"📁 Preuves ({len(alerts)} alerte(s))")
        if not alerts:
            st.success("Aucun bagage abandonné détecté sur cette séquence.")
        for ev in alerts:
            with st.expander(f"🚨 {ev.kind} — bagage B{ev.luggage_id % 10000} à t = {ev.t:.1f} s", expanded=True):
                c1, c2 = st.columns(2)
                if ev.snapshot and Path(ev.snapshot).exists():
                    c1.image(ev.snapshot, caption="Capture au moment de l'alerte")
                if ev.clip and Path(ev.clip).exists():
                    time.sleep(0.5)
                    c2.video(ev.clip)
                    c2.download_button("Télécharger le clip preuve", Path(ev.clip).read_bytes(),
                                       file_name=Path(ev.clip).name, key=ev.clip)
                st.json({k: v for k, v in ev.__dict__.items() if k not in ("snapshot", "clip")})
        if pipe.recorder is not None and pipe.recorder.csv.exists():
            st.download_button("Télécharger le journal (CSV)", pipe.recorder.csv.read_bytes(),
                               file_name=pipe.recorder.csv.name)
else:
    with col_video:
        st.info("Choisissez une source dans la barre latérale puis cliquez sur **Lancer l'analyse**.\n\n"
                "Astuce : `python tools/make_synthetic_video.py` crée une scène de démonstration "
                "utilisable sans GPU (détecteur *mock*).")
