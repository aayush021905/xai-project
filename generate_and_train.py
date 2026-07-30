# generate_and_train.py
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib


def generate_synthetic_pose_data(num_samples_per_class=400):
    """Generates realistic exercise biomechanics landmark dataset."""
    print("📊 Generating biomechanical pose dataset...")
    np.random.seed(42)

    data = []

    # 1. Label 0: Good Form (Optimal Depth 70°-100°, balanced hip 65°-95°, low lean <25°, safe knee dist)
    for _ in range(num_samples_per_class):
        knee_angle = np.random.uniform(70, 100)
        hip_angle = np.random.uniform(65, 95)
        torso_lean = np.random.uniform(5, 25)
        knee_dist = np.random.uniform(180, 240)
        data.append([knee_angle, hip_angle, torso_lean, knee_dist, 0])

    # 2. Label 1: Knee Cave (Valgus) (Good depth/hip, but collapsed knee distance)
    for _ in range(num_samples_per_class):
        knee_angle = np.random.uniform(70, 100)
        hip_angle = np.random.uniform(65, 95)
        torso_lean = np.random.uniform(10, 30)
        knee_dist = np.random.uniform(80, 140)
        data.append([knee_angle, hip_angle, torso_lean, knee_dist, 1])

    # 3. Label 2: Shallow Depth (Not bending enough: Knee angle > 115°)
    for _ in range(num_samples_per_class):
        knee_angle = np.random.uniform(115, 160)
        hip_angle = np.random.uniform(110, 150)
        torso_lean = np.random.uniform(2, 20)
        knee_dist = np.random.uniform(170, 230)
        data.append([knee_angle, hip_angle, torso_lean, knee_dist, 2])

    columns = ['knee_angle', 'hip_angle', 'torso_lean', 'knee_distance', 'label']
    df = pd.DataFrame(data, columns=columns)
    
    csv_file = os.path.join(_PROJECT_ROOT, "pose_dataset.csv")
    df.to_csv(csv_file, index=False)
    print(f"✅ Created '{csv_file}' with {len(df)} total biomechanics samples!")
    return df


def train_model():
    """Trains a Random Forest Model and exports xai_model.pkl without pickling errors."""
    df = generate_synthetic_pose_data()

    feature_names = ['knee_angle', 'hip_angle', 'torso_lean', 'knee_distance']
    X = df[feature_names]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🧠 Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%")

    # Store training array instead of raw LIME object to avoid PicklingError
    artifacts = {
        'model': model,
        'X_train': np.array(X_train),
        'feature_names': feature_names,
        'class_names': ['Good Form', 'Knee Cave', 'Shallow Depth']
    }

    model_out = os.path.join(_PROJECT_ROOT, 'xai_model.pkl')
    joblib.dump(artifacts, model_out)
    print(f"💾 Saved model artifacts to '{model_out}' successfully!")


if __name__ == "__main__":
    train_model()