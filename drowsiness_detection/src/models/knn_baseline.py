# src/models/knn_baseline.py
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import numpy as np

class GeometricKNNClassifier:
    """
    KNN classifier on geometric features.
    No GPU required. Provides interpretable baseline.
    Expected accuracy on UTA-RLDD: ~88–92%.
    Literature benchmark: 98.8% with highly optimized feature engineering.
    """

    def __init__(self, n_neighbors: int = 7):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),           # Essential — EAR and degrees have different scales
            ("knn", KNeighborsClassifier(
                n_neighbors=n_neighbors,
                metric="euclidean",
                weights="distance",                  # Closer neighbors have higher weight
                n_jobs=-1                            # Use all CPU cores
            ))
        ])

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.pipeline.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def evaluate_loso(self, X: np.ndarray, y: np.ndarray, subjects: np.ndarray):
        """Leave-One-Subject-Out cross-validation."""
        from sklearn.model_selection import LeaveOneGroupOut
        logo = LeaveOneGroupOut()
        scores = cross_val_score(self.pipeline, X, y, groups=subjects,
                                  cv=logo, scoring="f1_macro", n_jobs=-1)
        return scores.mean(), scores.std()
