# exercises/squat.py — Squat exercise definition

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exercise_base import ExerciseDefinition, JointCheck, RepTrigger


def get_definition() -> ExerciseDefinition:
    return ExerciseDefinition(
        name="Squat",
        description="Standard bodyweight squat exercise to monitor knee flexion and hip depth.",
        valid_views=["FRONT", "SIDE"],
        joint_checks=[
            JointCheck(
                display_name="Knee Flexion",
                landmark_a="left_hip",
                landmark_b="left_knee",
                landmark_c="left_ankle",
                min_angle=70.0,
                optimal_angle=90.0,
                max_angle=160.0,
                alert_too_low="Knee bending too deep",
                alert_too_high="Keep knees slightly flexed",
                check_in_views=["FRONT", "SIDE"],
                use_3d=True,
                is_rep_driver=True,
            ),
            JointCheck(
                display_name="Hip Angle",
                landmark_a="left_shoulder",
                landmark_b="left_hip",
                landmark_c="left_knee",
                min_angle=60.0,
                optimal_angle=90.0,
                max_angle=170.0,
                alert_too_low="Bending torso too far forward",
                alert_too_high="Hips not flexed enough",
                check_in_views=["SIDE"],
                use_3d=True,
                is_rep_driver=False,
            ),
        ],
        rep_trigger=RepTrigger(
            joint_display_name="Knee Flexion",
            enter_angle=140.0,
            exit_angle=155.0,
            depth_target=100.0,
            depth_alert="Squat deeper for full rep",
            direction="decrease",
        ),
        extra_checks=[],
        gemini_errors=[],
    )


if __name__ == "__main__":
    from exercise_runner import run_exercise
    run_exercise(get_definition())
