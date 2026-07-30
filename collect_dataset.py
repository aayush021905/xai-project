import time
import cv2 # pyright: ignore[reportMissingImports]
import pandas as pd
import numpy as np
from camera import init_camera
from pose import setup_pose, detect_pose
from math_utils import calculate_angle_2d
from landmarks import LM
from drawing import draw_skeleton  # Uses your existing drawing utility if available

# Output file
DATASET_FILE = "pose_dataset.csv"


class PoseDetector:
    def __init__(self):
        self.landmarker = setup_pose()

    def process(self, frame):
        result = detect_pose(self.landmarker, frame)
        if result is None or not result.pose_landmarks:
            return None, frame
        return result.pose_landmarks[0], frame


def extract_features(landmarks):
    """Extract key joint angles as a flat array of features."""
    left_knee = calculate_angle_2d(landmarks, LM['left_hip'], LM['left_knee'], LM['left_ankle'])
    right_knee = calculate_angle_2d(landmarks, LM['right_hip'], LM['right_knee'], LM['right_ankle'])
    left_hip = calculate_angle_2d(landmarks, LM['left_shoulder'], LM['left_hip'], LM['left_knee'])
    
    # Calculate knee-to-ankle width ratio (useful for knee cave)
    left_knee_x = landmarks[LM['left_knee']].x
    right_knee_x = landmarks[LM['right_knee']].x
    left_ankle_x = landmarks[LM['left_ankle']].x
    right_ankle_x = landmarks[LM['right_ankle']].x
    
    knee_dist = abs(left_knee_x - right_knee_x)
    ankle_dist = abs(left_ankle_x - right_ankle_x) + 1e-6
    knee_ankle_ratio = knee_dist / ankle_dist

    return [left_knee, right_knee, left_hip, knee_ankle_ratio]


def main():
    cam = init_camera()
    detector = PoseDetector()
    data = []
    
    label = input("Enter label for this session (0 = Good, 1 = Knee Cave, 2 = Shallow Depth): ")
    
    print("\nStarting camera... You have 3 seconds to get into position!")
    # 3-second delay loop
    for i in range(3, 0, -1):
        print(f"Recording in {i}...")
        time.sleep(1)

    print("🔴 RECORDING STARTED! Perform reps now. Press 'q' to finish.")

    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            break

        landmarks, annotated_frame = detector.process(frame)
        if landmarks:
            feats = extract_features(landmarks)
            feats.append(int(label))
            data.append(feats)
            
            # Visual counter
            cv2.putText(annotated_frame, f"Recorded Samples: {len(data)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Data Collector", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    cols = ['left_knee_angle', 'right_knee_angle', 'left_hip_angle', 'knee_ankle_ratio', 'target']
    df = pd.DataFrame(data, columns=cols)
    
    # Append or create new CSV
    try:
        df_old = pd.read_csv(DATASET_FILE)
        df = pd.concat([df_old, df], ignore_index=True)
    except FileNotFoundError:
        pass
        
    df.to_csv(DATASET_FILE, index=False)
    print(f"\n✅ Saved {len(data)} rows to {DATASET_FILE}")


if __name__ == "__main__":
    main()