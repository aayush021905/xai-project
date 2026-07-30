# pyright: ignore[reportMissingImports]
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from lime.lime_tabular import LimeTabularExplainer

# Dataset output location
DATASET_FILE = "pose_dataset.csv"
MODEL_FILE = "xai_model.pkl"
EXPLAINER_FILE = "lime_explainer.pkl"

def main():
    try:
        df = pd.read_csv(DATASET_FILE)
    except FileNotFoundError:
        print(f"❌ Error: Could not find '{DATASET_FILE}'. Run collect_dataset.py first!")
        return

    print(f"📊 Loaded {len(df)} samples from {DATASET_FILE}.")

    # 1. Separate features and target label
    X = df.drop(columns=['target'])
    y = df['target']

    feature_names = list(X.columns)
    class_names = ['Good Form', 'Knee Cave', 'Shallow Depth']

    # 2. Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )

    # 3. Train Classifier
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test) if len(X_test) > 0 else model.score(X_train, y_train)
    print(f"✅ Model training complete. Accuracy: {accuracy * 100:.2f}%")

    # 4. Build LIME Tabular Explainer
    explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    # 5. Save model and explainer artifacts
    joblib.dump(model, MODEL_FILE)
    joblib.dump(explainer, EXPLAINER_FILE)
    print(f"💾 Saved artifacts: '{MODEL_FILE}' and '{EXPLAINER_FILE}'\n")

if __name__ == "__main__":
    main()