# xai_engine.py
import os
import sys
import numpy as np
import joblib

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False

from landmarks import LM
from math_utils import calculate_angle_2d, torso_lean


class XAIEngine:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(PROJECT_ROOT, "xai_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file '{model_path}' not found.")

        artifacts = joblib.load(model_path)
        self.model = artifacts['model']
        self.feature_names = artifacts.get('feature_names', ['knee_angle', 'hip_angle', 'torso_lean', 'knee_distance'])
        self.class_names = artifacts.get('class_names', ['Good Form', 'Knee Cave', 'Shallow Depth'])

        # Build LIME explainer on load
        self.explainer = None
        if HAS_LIME and 'X_train' in artifacts:
            try:
                self.explainer = LimeTabularExplainer(
                    training_data=artifacts['X_train'],
                    feature_names=self.feature_names,
                    class_names=self.class_names,
                    mode='classification'
                )
            except Exception as e:
                print(f"⚠️ Could not initialize LIME Explainer: {e}")

    def extract_features(self, landmarks, w=1280, h=720):
        pts = {}
        for name, idx in LM.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                pts[name] = (int(lm.x * w), int(lm.y * h))

        required = ['left_hip', 'left_knee', 'left_ankle', 'left_shoulder', 'right_knee']
        if not all(k in pts for k in required):
            return None

        knee_angle = calculate_angle_2d(pts['left_hip'], pts['left_knee'], pts['left_ankle'])
        hip_angle = calculate_angle_2d(pts['left_shoulder'], pts['left_hip'], pts['left_knee'])
        lean = torso_lean(pts['left_shoulder'], pts['left_hip'])
        knee_dist = abs(pts['left_knee'][0] - pts['right_knee'][0])

        return [knee_angle, hip_angle, lean, knee_dist]

    def explain_frame(self, landmarks, w=1280, h=720):
        feats = self.extract_features(landmarks, w, h)
        if feats is None:
            return "Detecting Pose...", []

        feats_arr = np.array([feats])
        pred_idx = self.model.predict(feats_arr)[0]
        label = self.class_names[pred_idx]

        lime_reasons = []
        if self.explainer:
            try:
                exp = self.explainer.explain_instance(
                    feats_arr[0],
                    self.model.predict_proba,
                    num_features=2
                )
                lime_reasons = [f"{feat}: {weight:.2f}" for feat, weight in exp.as_list()]
            except Exception:
                pass

        return label, lime_reasons