# ╔══════════════════════════════════════════════════════════════════╗
# ║  gemini.py — Local LIME-based post-session coaching report      ║
# ║                                                                  ║
# ║  Generates a plain-English workout report using LIME feature     ║
# ║  attributions collected during the session. No internet or API  ║
# ║  key required — everything runs on your own machine.            ║
# ╚══════════════════════════════════════════════════════════════════╝

import cv2
import datetime
import numpy as np


# ── Plain-English advice per LIME feature ────────────────────────────────────
# Keys must match the feature_names stored inside xai_model.pkl.
# Each entry explains what the AI was looking at and how to fix it,
# in simple everyday language.

FEATURE_ADVICE = {
    "knee_angle": {
        "label": "How deep you squatted",
        "problem": "You may not be going down far enough when you squat.",
        "tips": [
            "Go down until your thighs are flat — like sitting into a chair.",
            "Practice squatting down to a low box or bench to get the feeling.",
            "Stretch your ankles every day — tight ankles stop you going deep.",
        ],
    },
    "hip_angle": {
        "label": "How your hips moved",
        "problem": "Your hips may be tilting too much, putting extra strain on your lower back.",
        "tips": [
            "Keep your back straight and tall when you lower yourself down.",
            "Tighten your stomach muscles before you start each squat.",
            "Try a hip flexor stretch after your session to loosen up.",
        ],
    },
    "torso_lean": {
        "label": "How much you leaned forward",
        "problem": "Your upper body is tilting too far forward when you go down.",
        "tips": [
            "Keep your chest up the whole time — imagine balancing a book on your head.",
            "Hold a water bottle out in front at chest level while you squat (this forces you to stay upright).",
            "Roll a ball or foam roller along your upper back to loosen stiffness.",
        ],
    },
    "knee_distance": {
        "label": "Whether your knees caved in",
        "problem": "Your knees are moving inward instead of staying above your toes.",
        "tips": [
            "Push your knees outward so they point in the same direction as your toes.",
            "Place a resistance band just above your knees — it gives you instant feedback.",
            "Strengthen your outer hip muscles with clamshell exercises.",
        ],
    },
}

# Fallback advice when a feature name is not found in the table above
_DEFAULT_ADVICE = {
    "label": "Body movement pattern",
    "problem": "The AI noticed this body movement as significant during your session.",
    "tips": [
        "Focus on slow, controlled movements on each repetition.",
        "Record yourself and compare to a correct demonstration video.",
    ],
}

# Human-readable alert messages (matching posture_checks.py output)
ALERT_PLAIN_NAMES = {
    "Knees caving in — push knees out":       "Your knees were caving inward",
    "Leaning too far forward — chest up":      "You were leaning too far forward",
    "Knee past toes — sit back more":          "Your knee went too far past your toes",
    "Not deep enough":                         "You were not squatting deep enough",
    "Heels lifting — press heels down":        "Your heels lifted off the ground",
    "Lower back rounding — brace your core":   "Your lower back was rounding",
    "Neck not neutral — look straight ahead":  "Your neck was not in a straight position",
}


# ── Report builder ────────────────────────────────────────────────────────────

def build_local_report(exercise_name: str, total_reps: int,
                       alert_counter, lime_counter) -> str:
    """
    Builds a plain-English, LIME-focused coaching report from session data.
    All inputs come directly from exercise_runner.py — no API needed.

    Parameters
    ----------
    exercise_name : str         Name of the exercise performed.
    total_reps    : int         Total reps completed this session.
    alert_counter : Counter     Maps alert string → number of frames it fired.
    lime_counter  : Counter     Maps LIME feature string → times it was top driver.
    """
    now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")
    lines = []

    # ── Header ──────────────────────────────────────────────────────────────
    lines += [
        "YOUR WORKOUT REPORT",
        "=" * 50,
        f"Exercise:   {exercise_name}",
        f"Date:       {now}",
        f"Total Reps: {total_reps}",
        "",
    ]

    # ── LIME Feature Analysis ────────────────────────────────────────────────
    lines += [
        "## What the AI Noticed Most  (LIME Analysis)",
        "",
        "Your AI coach watched every movement and measured 4 things",
        "about your body. Here is what mattered most in your session:",
        "",
    ]

    if lime_counter:
        # Parse the lime_counter entries — stored as "feature_name: weight" strings
        # or plain feature names depending on XAIEngine version.
        feature_totals: dict[str, float] = {}
        for entry, count in lime_counter.items():
            # Entry format from xai_engine: "knee_angle: 0.43"  or just "knee_angle"
            feature_name = entry.split(":")[0].strip()
            feature_totals[feature_name] = feature_totals.get(feature_name, 0) + count

        total_weight = max(sum(feature_totals.values()), 1)
        ranked = sorted(feature_totals.items(), key=lambda x: -x[1])

        bar_fill = "\u2588"   # █
        bar_empty = "\u2591"  # ░
        bar_len = 10

        for rank, (feat, weight) in enumerate(ranked[:4], start=1):
            pct = int(round(weight / total_weight * 100))
            filled = int(bar_len * pct / 100)
            bar = bar_fill * filled + bar_empty * (bar_len - filled)
            advice = FEATURE_ADVICE.get(feat, _DEFAULT_ADVICE)
            label = advice["label"]
            lines.append(f"  {rank}. {label:<34} [{bar}]  {pct}%")
            if rank == 1:
                lines.append("     The AI flagged this the most.")
            elif rank == 2:
                lines.append("     This was the second biggest factor.")
            elif rank >= 3:
                lines.append("     This was a smaller but still noticeable factor.")
            lines.append("")
    else:
        lines += [
            "  The AI model did not collect enough data this session.",
            "  Try completing more reps so the AI can give better feedback.",
            "",
        ]

    # ── Rule-Based Posture Alerts ────────────────────────────────────────────
    lines += [
        "## Problems Spotted During Your Session",
        "",
        "These were caught by the live pose sensor:",
        "",
    ]

    if alert_counter:
        for alert, count in sorted(alert_counter.items(), key=lambda x: -x[1]):
            plain = ALERT_PLAIN_NAMES.get(alert, alert)
            lines.append(f"  !  {plain:<48}  ({count} times)")
        lines.append("")
    else:
        lines += ["  No posture problems were detected. Great session!", ""]

    # ── How to Improve ───────────────────────────────────────────────────────
    lines += [
        "## How to Improve  (based on AI analysis)",
        "",
    ]

    if lime_counter:
        feature_totals_sorted = sorted(feature_totals.items(), key=lambda x: -x[1])
        shown = 0
        for feat, _ in feature_totals_sorted:
            if shown >= 2:
                break
            advice = FEATURE_ADVICE.get(feat, _DEFAULT_ADVICE)
            rank_label = "Biggest issue" if shown == 0 else "Second issue"
            lines += [
                f"  [{rank_label} — {advice['label']}]",
                f"  Problem: {advice['problem']}",
                "  Try this:",
            ]
            for tip in advice["tips"]:
                lines.append(f"    - {tip}")
            lines.append("")
            shown += 1
    else:
        lines += [
            "  Keep practising — the AI needs more data to give specific tips.",
            "",
        ]

    # ── Focus for next session ───────────────────────────────────────────────
    lines += ["## Focus for Your Next Session", ""]

    if lime_counter:
        top_feat = max(feature_totals, key=feature_totals.get)
        advice = FEATURE_ADVICE.get(top_feat, _DEFAULT_ADVICE)
        lines += [
            f"  Main goal: Work on — {advice['label']}",
            f"  Simple tip: {advice['tips'][0]}",
            "",
        ]
    else:
        lines += ["  Complete more reps next time so the AI can give you a goal.", ""]

    lines += ["=" * 50]

    return "\n".join(lines)


# ── Save to disk ──────────────────────────────────────────────────────────────

def save_report_to_file(report_text: str, exercise_name: str,
                        filename: str = "xai_report.txt") -> None:
    """Saves the plain-text report to xai_report.txt with a timestamp header."""
    header = (
        f"{'=' * 50}\n"
        f"  XAI / LIME LOCAL REPORT\n"
        f"{'=' * 50}\n"
        f"Saved: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Exercise: {exercise_name}\n"
        f"{'=' * 50}\n\n"
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(header + report_text + "\n")
    print(f"\n📄 Report saved to: {filename}")


# ── Scrollable OpenCV report window ──────────────────────────────────────────

def _wrap_text(text: str, max_chars: int) -> list:
    """Word-wraps text to fit within max_chars per line, preserving blank lines."""
    out = []
    for paragraph in text.split("\n"):
        if paragraph.strip() == "":
            out.append("")
            continue
        words, line = paragraph.split(), ""
        for word in words:
            if len(line) + len(word) + 1 <= max_chars:
                line += ("" if not line else " ") + word
            else:
                if line:
                    out.append(line)
                line = word
        if line:
            out.append(line)
    return out


def show_report_window(report_text: str) -> None:
    """
    Displays the local LIME coaching report in a scrollable OpenCV window.
    The report text is pre-built locally — no network call, opens instantly.

    Controls: UP / W = scroll up   DOWN / S = scroll down   Q / ESC = close
    """
    WIN   = "XAI Workout Report"
    WIN_W, WIN_H = 900, 700
    BG    = (18, 18, 28)
    HDR   = (0, 165, 255)
    TXT   = (220, 220, 230)
    DIM   = (90, 90, 110)
    SEC   = (100, 210, 140)   # section headers  (## lines)
    WARN  = (60, 120, 255)    # problem lines     (! lines)
    FONT  = cv2.FONT_HERSHEY_SIMPLEX
    LINE_H   = 26
    MARGIN_X = 32
    MAX_CHARS = (WIN_W - MARGIN_X * 2) // 8

    lines = _wrap_text(report_text, MAX_CHARS)
    scroll = 0

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, WIN_W, WIN_H)

    while True:
        canvas = np.full((WIN_H, WIN_W, 3), BG, dtype=np.uint8)

        # Top header bar
        cv2.rectangle(canvas, (0, 0), (WIN_W, 52), (10, 10, 20), -1)
        cv2.putText(canvas, "XAI WORKOUT REPORT  (Local LIME Analysis)",
                    (MARGIN_X, 34), FONT, 0.65, HDR, 1, cv2.LINE_AA)
        cv2.putText(canvas, "W/S or UP/DOWN = scroll    Q/ESC = close",
                    (WIN_W - 350, 34), FONT, 0.35, DIM, 1)
        cv2.line(canvas, (0, 52), (WIN_W, 52), HDR, 1)

        body_top    = 66
        body_bottom = WIN_H - 34
        visible_h   = body_bottom - body_top
        max_lines   = visible_h // LINE_H
        total_lines = len(lines)
        max_scroll  = max(0, total_lines - max_lines)
        scroll      = max(0, min(scroll, max_scroll))

        y = body_top + LINE_H
        for line in lines[scroll: scroll + max_lines]:
            if line.startswith("## "):
                # Section heading — render without the "## " prefix
                cv2.putText(canvas, line[3:], (MARGIN_X, y),
                            FONT, 0.52, SEC, 1, cv2.LINE_AA)
            elif line.startswith("  !"):
                # Posture alert line
                cv2.putText(canvas, line, (MARGIN_X, y),
                            FONT, 0.44, WARN, 1, cv2.LINE_AA)
            elif line.startswith("="):
                # Separator line — draw as a coloured rule
                cv2.line(canvas, (MARGIN_X, y - 8),
                         (WIN_W - MARGIN_X, y - 8), (50, 50, 70), 1)
            else:
                cv2.putText(canvas, line, (MARGIN_X, y),
                            FONT, 0.44, TXT, 1, cv2.LINE_AA)
            y += LINE_H

        # Scrollbar
        if total_lines > max_lines:
            sb_h = max(20, int(visible_h * max_lines / total_lines))
            sb_y = body_top + int(visible_h * scroll / max(1, total_lines))
            sb_y = min(sb_y, body_bottom - sb_h)
            cv2.rectangle(canvas, (WIN_W - 10, body_top),
                          (WIN_W - 5, body_bottom), (35, 35, 50), -1)
            cv2.rectangle(canvas, (WIN_W - 10, sb_y),
                          (WIN_W - 5, sb_y + sb_h), HDR, -1)

        # Status bar
        cv2.line(canvas, (0, body_bottom + 2),
                 (WIN_W, body_bottom + 2), (40, 40, 55), 1)
        cv2.putText(canvas, "Report generated locally — no internet required.",
                    (MARGIN_X, WIN_H - 10), FONT, 0.35, DIM, 1)

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(60) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key == 82 or key == ord('w'):   # UP arrow or W
            scroll = max(0, scroll - 3)
        elif key == 84 or key == ord('s'):   # DOWN arrow or S
            scroll += 3

    cv2.destroyWindow(WIN)
