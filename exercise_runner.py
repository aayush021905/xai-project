# exercise_runner.py
import os
import sys
import cv2
import math
import time
import datetime
from collections import Counter

# Dynamic path setup
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from camera import init_camera
from pose import setup_pose, detect_pose
from landmarks import LM

try:
    from xai_engine import XAIEngine
except ImportError:
    XAIEngine = None

# Local LIME report (no API key or internet required)
from gemini import build_local_report, save_report_to_file, show_report_window


# Skeleton connection map for body posture lines
SKELETON_CONNECTIONS = [
    ('left_shoulder', 'right_shoulder'),
    ('left_shoulder', 'left_hip'),
    ('right_shoulder', 'right_hip'),
    ('left_hip', 'right_hip'),
    ('left_shoulder', 'left_elbow'),
    ('left_elbow', 'left_wrist'),
    ('right_shoulder', 'right_elbow'),
    ('right_elbow', 'right_wrist'),
    ('left_hip', 'left_knee'),
    ('left_knee', 'left_ankle'),
    ('left_ankle', 'left_heel'),
    ('left_ankle', 'left_foot_index'),
    ('right_hip', 'right_knee'),
    ('right_knee', 'right_ankle'),
    ('right_ankle', 'right_heel'),
    ('right_ankle', 'right_foot_index')
]


def calculate_angle(a, b, c):
    """Calculates 2D angle (in degrees) at joint b given points a, b, c."""
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    return 360.0 - ang if ang > 180.0 else ang


def draw_skeleton(frame, pts, has_error=False):
    """Draws posture lines (Green = Good Form, Red = Form Error)."""
    line_color = (0, 0, 255) if has_error else (0, 255, 0)
    node_color = (0, 0, 255) if has_error else (0, 255, 255)

    for joint_a, joint_b in SKELETON_CONNECTIONS:
        if joint_a in pts and joint_b in pts:
            cv2.line(frame, pts[joint_a], pts[joint_b], line_color, 3)

    for pt in pts.values():
        cv2.circle(frame, pt, 5, node_color, -1)


def get_landmark_pts(landmarks, width, height):
    """Convert MediaPipe normalized landmarks to pixel dictionary."""
    pts = {}
    for name, idx in LM.items():
        if idx < len(landmarks):
            lm = landmarks[idx]
            pts[name] = (int(lm.x * width), int(lm.y * height))
    return pts


def run_exercise(definition):
    """
    Runs the exercise tracking session, collects LIME data every frame,
    then generates a fully local LIME coaching report when the session ends.
    """
    print(f"\n🚀 Launching: {definition.name}")
    print(f"📋 Details: {definition.description}\n")

    cam = init_camera()
    landmarker = setup_pose()

    xai_instance = None
    if XAIEngine is not None:
        try:
            xai_instance = XAIEngine()
        except Exception as e:
            print(f"⚠️ XAI Status: Running in rule-only mode ({e})")

    stage = "UP"
    rep_count = 0
    active_alerts = []

    # Analytics & LIME Feature Counters
    alert_counter = Counter()
    lime_counter = Counter()

    # Video Recorder — saves session locally for your own review
    video_filename = "session_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_filename, fourcc, 20.0, (1280, 720))

    window_title = f"Rehab Trainer — {definition.name}"
    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)

    empty_frame_count = 0
    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            empty_frame_count += 1
            if empty_frame_count > 30:
                print("⚠️ Camera stream ended or disconnected.")
                break
            time.sleep(0.03)
            continue
        else:
            empty_frame_count = 0


        frame = cv2.resize(frame, (1280, 720))
        h, w, _ = frame.shape
        result = detect_pose(landmarker, frame)
        landmarks = None

        if isinstance(result, tuple):
            landmarks, _ = result
        elif result and hasattr(result, 'pose_landmarks') and result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

        active_alerts.clear()
        ai_label = "Detecting Pose..."
        lime_reasons = []

        if landmarks:
            pts = get_landmark_pts(landmarks, w, h)

            # 1. Custom Posture Checks
            extra_checks = getattr(definition, 'extra_checks', [])
            for check_fn in extra_checks:
                try:
                    alert = check_fn(landmarks, pts, w, h, stage)
                    if alert:
                        active_alerts.append(alert)
                except Exception:
                    pass

            # 2. Dynamic Rep Counter Logic
            if hasattr(definition, 'check_rep'):
                rep_count, stage = definition.check_rep(landmarks, pts, rep_count, stage)
            elif 'left_hip' in pts and 'left_knee' in pts and 'left_ankle' in pts:
                knee_angle = calculate_angle(pts['left_hip'], pts['left_knee'], pts['left_ankle'])
                if knee_angle < 105 and stage == "UP":
                    stage = "DOWN"
                elif knee_angle > 150 and stage == "DOWN":
                    rep_count += 1
                    stage = "UP"

            if active_alerts:
                alert_counter.update(active_alerts)

            # 3. Draw Skeleton Lines (Red = error, Green = good)
            has_error = len(active_alerts) > 0
            draw_skeleton(frame, pts, has_error=has_error)

            # 4. XAI & LIME Feature Extraction — runs fully on-device
            if xai_instance:
                try:
                    ai_label, lime_reasons = xai_instance.explain_frame(landmarks)
                    if lime_reasons:
                        if isinstance(lime_reasons, list):
                            lime_counter.update([str(r) for r in lime_reasons])
                        else:
                            lime_counter.update([str(lime_reasons)])
                except Exception:
                    ai_label = "Tracking Active"

        # --- GRAPHIC HUD OVERLAY ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (520, 170), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title & Reps
        cv2.putText(frame, f"{definition.name} | Reps: {rep_count} [{stage}]",
                    (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # AI Status
        status_color = (0, 255, 0) if not active_alerts else (0, 0, 255)
        cv2.putText(frame, f"AI Status: {ai_label}", (25, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Posture Alerts
        y = 110
        if active_alerts:
            for alert in active_alerts[:2]:
                cv2.putText(frame, f"! {alert}", (25, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                y += 25
        else:
            cv2.putText(frame, "Form Alignment: Optimal", (25, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        # Record Frame
        out.write(frame)

        cv2.imshow(window_title, frame)

        # Exit on 'q' or Window 'X'
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            break

    # Release resources
    out.release()
    cam.release()
    cv2.destroyAllWindows()

    print(f"\n✅ Session complete — {rep_count} rep(s) recorded.")
    print("📊 Generating your local LIME report...")

    # --- BUILD & SHOW LOCAL LIME REPORT (no internet / API key needed) ---
    report = build_local_report(
        exercise_name=definition.name,
        total_reps=rep_count,
        alert_counter=alert_counter,
        lime_counter=lime_counter,
    )

    # Save plain-text copy to xai_report.txt
    save_report_to_file(report, definition.name)

    # Show interactive scrollable report window
    show_report_window(report)


if __name__ == "__main__":
    from exercises.squat import get_definition
    run_exercise(get_definition())