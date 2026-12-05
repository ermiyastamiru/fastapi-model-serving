"""Train a small model and save it to model.joblib."""
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

if __name__ == "__main__":
    data = load_iris()
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    scores = cross_val_score(model, data.data, data.target, cv=5)
    print(f"CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")
    model.fit(data.data, data.target)
    joblib.dump({"model": model, "classes": list(data.target_names)}, "model.joblib")
    print("Saved model.joblib")
