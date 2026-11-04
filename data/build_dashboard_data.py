"""
Builds precomputed payload for the web dashboard (index.html) deployed on Vercel.
Calculates classification metrics, confusion matrices, student predictions,
graph analytics, and K-Means clustering for k=2..5.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, silhouette_score
)

def build_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_path = os.path.join(base_dir, "data", "student_features.csv")
    actions_path = os.path.join(base_dir, "data", "mooc_actions.tsv")
    labels_path = os.path.join(base_dir, "data", "mooc_action_labels.tsv")
    output_path = os.path.join(base_dir, "data", "dashboard_data.json")

    features = pd.read_csv(features_path)
    actions = pd.read_csv(actions_path, sep="\t")
    labels = pd.read_csv(labels_path, sep="\t")

    feature_cols = [
        "total_actions", "unique_targets", "avg_time_gap",
        "exam_attempt_rate", "graph_in_degree", "graph_out_degree", "final_score"
    ]

    for col in feature_cols + ["dropout"]:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    features = features.dropna(subset=feature_cols + ["dropout"]).copy()
    features["dropout"] = features["dropout"].astype(int)

    X = features[feature_cols]
    y = features["dropout"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(random_state=42, dual=False, max_iter=2000))
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=500))
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Naive Bayes": GaussianNB()
    }

    metrics = {}
    cms = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        metrics[name] = {
            "Accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "F1-Score": round(float(f1_score(y_test, pred, zero_division=0)), 4)
        }
        cms[name] = confusion_matrix(y_test, pred).tolist()

    student_preds = {}
    for _, row in features.iterrows():
        sid = str(int(row["student_id"]))
        row_df = pd.DataFrame([row[feature_cols].values], columns=feature_cols)
        student_preds[sid] = {
            name: int(m.predict(row_df)[0]) for name, m in models.items()
        }

    # K-Means clustering
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features[feature_cols])
    kmeans_data = {}
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = km.fit_predict(scaled).tolist()
        sil = float(silhouette_score(scaled, cluster_labels))
        temp_df = features.copy()
        temp_df["Cluster"] = cluster_labels
        summ = temp_df.groupby("Cluster").agg(
            Learners=("student_id", "count"),
            Mean_Actions=("total_actions", "mean"),
            Mean_Activities=("unique_targets", "mean"),
            Dropout_Rate=("dropout", "mean")
        ).reset_index()
        summ["Dropout_Rate"] = (summ["Dropout_Rate"] * 100).round(2)
        summ["Mean_Actions"] = summ["Mean_Actions"].round(2)
        summ["Mean_Activities"] = summ["Mean_Activities"].round(2)
        kmeans_data[str(k)] = {
            "silhouette": round(sil, 4),
            "summary": summ.to_dict(orient="records"),
            "labels": cluster_labels
        }

    unique_users = int(actions["USERID"].nunique())
    unique_targets = int(actions["TARGETID"].nunique())
    total_edges = int(len(actions))
    density = round(total_edges / (unique_users * unique_targets), 4)

    top_connected = features[
        ["student_id", "graph_in_degree", "graph_out_degree", "total_actions"]
    ].sort_values("graph_out_degree", ascending=False).head(20).to_dict(orient="records")

    payload = {
        "summary": {
            "total_learners": int(features["student_id"].nunique()),
            "total_interactions": total_edges,
            "dropout_count": int(features["dropout"].sum()),
            "dropout_rate": round(float(features["dropout"].mean() * 100), 2),
            "unique_students": unique_users,
            "unique_activities": unique_targets,
            "graph_density": density,
            "avg_in_degree": round(float(features["graph_in_degree"].mean()), 2),
            "avg_out_degree": round(float(features["graph_out_degree"].mean()), 2)
        },
        "models": {
            "metrics": metrics,
            "confusion_matrices": cms,
            "student_predictions": student_preds
        },
        "kmeans": kmeans_data,
        "top_connected": top_connected,
        "sample_actions": actions.head(300).to_dict(orient="records"),
        "sample_labels": labels.head(300).to_dict(orient="records")
    }

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Generated {output_path} ({os.path.getsize(output_path)} bytes)")

if __name__ == "__main__":
    build_data()

