import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import av
import cv2
import joblib
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

ROOT = Path(__file__).resolve().parent.parent  # ActSense folder
sys.path.append(str(ROOT))

from computer_vision.pose_detection import PoseDetector
from machine_learning.predict import ActivityPredictor

MODEL_FILE = ROOT / "machine_learning" / "models" / "activity_rf.pkl"
FALLBACK_ACTIONS = ["Standing", "Sitting", "Walking", "Running", "Jumping"]
MIN_CONFIDENCE = 50  # % threshold to filter weak guesses
MAX_PEOPLE = 4

st.set_page_config(
    page_title="ActSense AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_models():
    detector = PoseDetector(num_poses=MAX_PEOPLE, enable_hands=True, num_hands=4)
    rf_model = joblib.load(str(MODEL_FILE))
    return detector, rf_model


@st.cache_resource
def get_state():
    return {
        "lock": threading.Lock(),
        "predictors": {},      # {person_id: ActivityPredictor}
        "last_seen": {},       # {person_id: timestamp}
        "people_results": {},  # {person_id: {"activity", "confidence", "body_status", "status"}}
        "global_status": "Click START and allow the camera.",
        "history": [],
        "last_log": 0.0,
        "require_full_body": False,
    }


def get_supported_actions(rf_model):
    if hasattr(rf_model, "classes_") and len(rf_model.classes_) > 0:
        return [str(v) for v in rf_model.classes_]
    return FALLBACK_ACTIONS


def render_action_pills(actions, active_actions=None):
    """Displays all supported actions and highlights every currently active one."""
    active_set = {a.strip().lower() for a in (active_actions or []) if a}
    pills = []
    for action in actions:
        is_active = action.strip().lower() in active_set
        if is_active:
            style = (
                "background:#16a34a; color:#ffffff; border:1px solid #22c55e; "
                "font-weight:700; box-shadow:0 0 10px rgba(34,197,94,0.45);"
            )
        else:
            style = (
                "background:#1f2937; color:#d1d5db; border:1px solid #374151; "
                "font-weight:500;"
            )
        pills.append(
            f'<span style="display:inline-block; padding:6px 14px; margin:4px 6px 4px 0; '
            f'border-radius:999px; font-size:0.88rem; {style}">{action.upper()}</span>'
        )
    return f'<div style="margin:6px 0 12px 0;">{"".join(pills)}</div>'


def render_person_cards(people_results):
    """Renders a clean status card for each tracked person."""
    cards = []
    for pid in sorted(people_results.keys()):
        info = people_results[pid]
        act = info["activity"].upper() if info["activity"] else info["status"]
        conf = info["confidence"]
        body = info["body_status"]
        bar_w = min(int(conf), 100) if info["activity"] else 0
        accent = "#22c55e" if info["activity"] else "#6b7280"

        cards.append(
            f"""
            <div style="background:#111827; border:1px solid #374151; border-left:4px solid {accent};
                        border-radius:10px; padding:12px 16px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:700; font-size:1rem; color:#f9fafb;">Person {pid}</span>
                    <span style="font-size:0.8rem; color:#9ca3af;">{body}</span>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:6px;">
                    <span style="font-size:1.35rem; font-weight:700; color:{accent};">{act}</span>
                    <span style="font-size:0.95rem; color:#e5e7eb;">{f'{conf}%' if conf else '—'}</span>
                </div>
                <div style="background:#1f2937; height:6px; border-radius:999px; margin-top:8px; overflow:hidden;">
                    <div style="background:{accent}; width:{bar_w}%; height:100%;"></div>
                </div>
            </div>
            """
        )
    return "".join(cards)


def draw_person_badge(img, landmarks, text, is_confident=True):
    """Draws each person's predicted activity cleanly onto the video frame."""
    h, w, _ = img.shape
    nose = landmarks[0]
    x = max(10, min(w - 220, int(nose["x"] * w)))
    y = max(50, int(nose["y"] * h) + 5)

    bg_color = (22, 130, 58) if is_confident else (60, 60, 60)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 6, y + 4), bg_color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)


def flatten(landmarks):
    return [v for p in landmarks for v in (p["x"], p["y"], p["z"], p["visibility"])]


try:
    detector, rf_model = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()

state = get_state()
supported_actions = get_supported_actions(rf_model)

# --- Header ---
st.title("ActSense AI - Human Activity Recognition")
st.caption("Real-time Multi-Person Pose & Hand Tracking (MediaPipe) + Activity Classification (Random Forest)")


def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    img, data = detector.process_frame(img)
    people = data["people"]
    now = time.time()

    with state["lock"]:
        require_full_body = state["require_full_body"]
        active_pids = set()
        current_results = {}

        if not people:
            state["global_status"] = "No person detected. Stand or sit in front of the camera."
        else:
            state["global_status"] = ""
            for person in people:
                pid = person["person_id"]
                active_pids.add(pid)
                state["last_seen"][pid] = now

                if pid not in state["predictors"]:
                    state["predictors"][pid] = ActivityPredictor(model=rf_model)

                pred = state["predictors"][pid]
                body_status = "Full body" if person["full_body_visible"] else "Partial body"

                if require_full_body and not person["full_body_visible"]:
                    pred.reset()
                    current_results[pid] = {
                        "activity": None,
                        "confidence": 0.0,
                        "body_status": body_status,
                        "status": "Step back (full body needed)",
                    }
                    draw_person_badge(img, person["landmarks"], "Step back", is_confident=False)
                    continue

                activity, conf = pred.predict_frame(flatten(person["landmarks"]))

                if activity.startswith("Collecting"):
                    current_results[pid] = {
                        "activity": None,
                        "confidence": 0.0,
                        "body_status": body_status,
                        "status": "Collecting frames...",
                    }
                    draw_person_badge(img, person["landmarks"], "Collecting...", is_confident=False)
                else:
                    conf_pct = round(conf * 100, 1)
                    if conf_pct < MIN_CONFIDENCE:
                        current_results[pid] = {
                            "activity": None,
                            "confidence": conf_pct,
                            "body_status": body_status,
                            "status": f"Detecting... ({conf_pct}%)",
                        }
                        draw_person_badge(img, person["landmarks"], "Detecting...", is_confident=False)
                    else:
                        current_results[pid] = {
                            "activity": activity,
                            "confidence": conf_pct,
                            "body_status": body_status,
                            "status": "",
                        }
                        draw_person_badge(
                            img,
                            person["landmarks"],
                            f"{activity.upper()} {int(conf_pct)}%",
                            is_confident=True,
                        )

            # Log once per second for all confident people
            if now - state["last_log"] >= 1.0:
                logged = False
                for pid, res in current_results.items():
                    if res["activity"]:
                        state["history"].append(
                            {
                                "Time": time.strftime("%H:%M:%S"),
                                "Person": f"Person {pid}",
                                "Activity": res["activity"].upper(),
                                "Confidence (%)": res["confidence"],
                            }
                        )
                        logged = True
                if logged:
                    state["last_log"] = now

        # Clean up predictors for people who left the frame for >2 seconds
        for pid in list(state["predictors"].keys()):
            if pid not in active_pids and (now - state["last_seen"].get(pid, 0) > 2.0):
                del state["predictors"][pid]
                state["last_seen"].pop(pid, None)

        state["people_results"] = current_results

    return av.VideoFrame.from_ndarray(img, format="bgr24")


tab_live, tab_video = st.tabs(["Live Webcam", "Upload Video (.mp4)"])

with tab_live:
    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Live Camera Feed")
        ctx = webrtc_streamer(
            key="actsense",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=video_frame_callback,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            async_processing=True,
        )
        strict_full_body = st.checkbox(
            "Strict full-body check (tick for Walk / Run / Jump; keep off for seated view)",
            value=False,
        )
        with state["lock"]:
            state["require_full_body"] = strict_full_body

    with right:
        st.subheader("Supported Actions")
        pills_box = st.empty()
        status_box = st.empty()
        cards_box = st.empty()

    def show_prediction():
        with state["lock"]:
            global_status = state["global_status"]
            people_results = dict(state["people_results"])

        active_acts = [r["activity"] for r in people_results.values() if r["activity"]]
        pills_box.markdown(
            render_action_pills(supported_actions, active_acts),
            unsafe_allow_html=True,
        )

        if global_status:
            status_box.info(global_status)
            cards_box.empty()
        else:
            status_box.empty()
            cards_box.markdown(render_person_cards(people_results), unsafe_allow_html=True)

    if not ctx.state.playing:
        show_prediction()
        with state["lock"]:
            history_copy = list(state["history"])
        if history_copy:
            st.divider()
            h_col1, h_col2 = st.columns([4, 1])
            with h_col1:
                st.subheader("Session Analytics")
            with h_col2:
                if st.button("Clear History", use_container_width=True):
                    with state["lock"]:
                        state["history"] = []
                    st.rerun()

            df = pd.DataFrame(history_copy)
            c1, c2 = st.columns(2)
            with c1:
                st.dataframe(df, use_container_width=True)
            with c2:
                st.bar_chart(df["Activity"].value_counts())
            st.subheader("Confidence Over Time")
            st.line_chart(df.set_index("Time")["Confidence (%)"])

with tab_video:
    st.subheader("Test with a Pre-Recorded Video")
    st.caption("Supports single or multiple people in the clip.")
    uploaded = st.file_uploader("Upload a video clip", type=["mp4", "mov", "avi"])

    if uploaded is not None and st.button("Run Analysis on Video", type="primary"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        v_left, v_right = st.columns([1.3, 1])
        frame_slot = v_left.empty()
        v_pills_slot = v_right.empty()
        v_cards_slot = v_right.empty()

        vid_detector = None
        cap = cv2.VideoCapture(tmp_path)
        video_history = []
        vid_predictors = {}

        try:
            vid_detector = PoseDetector(num_poses=MAX_PEOPLE, enable_hands=True, num_hands=4)
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                annotated, data = vid_detector.process_frame(frame)
                people = data["people"]
                frame_results = {}

                for person in people:
                    pid = person["person_id"]
                    if pid not in vid_predictors:
                        vid_predictors[pid] = ActivityPredictor(model=rf_model)

                    act, conf = vid_predictors[pid].predict_frame(flatten(person["landmarks"]))
                    body_status = "Full body" if person["full_body_visible"] else "Partial body"

                    if act.startswith("Collecting"):
                        frame_results[pid] = {
                            "activity": None,
                            "confidence": 0.0,
                            "body_status": body_status,
                            "status": "Collecting...",
                        }
                    else:
                        conf_pct = round(conf * 100, 1)
                        if conf_pct >= MIN_CONFIDENCE:
                            frame_results[pid] = {
                                "activity": act,
                                "confidence": conf_pct,
                                "body_status": body_status,
                                "status": "",
                            }
                            draw_person_badge(
                                annotated,
                                person["landmarks"],
                                f"{act.upper()} {int(conf_pct)}%",
                                is_confident=True,
                            )
                            video_history.append(
                                {
                                    "Frame": frame_idx,
                                    "Person": f"Person {pid}",
                                    "Activity": act.upper(),
                                    "Confidence (%)": conf_pct,
                                }
                            )
                        else:
                            frame_results[pid] = {
                                "activity": None,
                                "confidence": conf_pct,
                                "body_status": body_status,
                                "status": f"Detecting... ({conf_pct}%)",
                            }

                if frame_idx % 2 == 0:
                    frame_slot.image(annotated, channels="BGR", use_container_width=True)
                    active_acts = [r["activity"] for r in frame_results.values() if r["activity"]]
                    v_pills_slot.markdown(
                        render_action_pills(supported_actions, active_acts),
                        unsafe_allow_html=True,
                    )
                    if frame_results:
                        v_cards_slot.markdown(render_person_cards(frame_results), unsafe_allow_html=True)

            if video_history:
                st.divider()
                vdf = pd.DataFrame(video_history)
                st.subheader("Video Activity Summary")
                st.bar_chart(vdf["Activity"].value_counts())
            else:
                st.info("No confident actions detected in this clip.")
        finally:
            if vid_detector is not None:
                vid_detector.close()
            cap.release()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

# Live update loop while webcam is running
if ctx.state.playing:
    with state["lock"]:
        detector.tracked_people.clear()
        state["predictors"].clear()
        state["last_seen"].clear()
        state["people_results"].clear()
    while ctx.state.playing:
        show_prediction()
        time.sleep(0.25)