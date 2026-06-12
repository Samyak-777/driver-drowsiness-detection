# drowsiness_detection/scripts/train_knn.py
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path

def train_knn(features_csv, model_output_path):
    """
    Trains KNN on pre-extracted features.
    """
    df = pd.read_csv(features_csv)
    
    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "val"]
    
    # Features: ear, mar, pitch, yaw, roll
    X_train = train_df[["ear", "mar", "pitch", "yaw", "roll"]]
    y_train = train_df["label"]
    
    X_val = val_df[["ear", "mar", "pitch", "yaw", "roll"]]
    y_val = val_df["label"]
    
    # 1. Scale Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    
    # 2. Train KNN
    print(f"Training KNN on {len(X_train)} samples...")
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
    knn.fit(X_train_scaled, y_train)
    
    # 3. Evaluate
    y_pred = knn.predict(X_val_scaled)
    print("\n[KNN VAL RESULTS]")
    print(classification_report(y_val, y_pred))
    
    # 4. Save
    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": knn, "scaler": scaler}, model_output_path)
    print(f"✓ KNN model saved to {model_output_path}")

if __name__ == "__main__":
    train_knn("data/features_baseline.csv", "models/knn_baseline.joblib")

