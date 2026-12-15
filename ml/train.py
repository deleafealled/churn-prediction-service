from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.download import download_telco_churn


def load_clean_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )


def plot_model_comparison(metrics: dict[str, dict[str, float]], out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    df_m = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
    df_melt = df_m.melt(
        id_vars="model",
        value_vars=["roc_auc", "pr_auc", "f1", "precision", "recall"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    sns.barplot(data=df_melt, x="metric", y="score", hue="model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Telco Churn Model Comparison (Test Split)")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(title="Model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    metrics: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    for name, (y_true, y_prob) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={metrics[name]['roc_auc']:.3f})")
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP={metrics[name]['pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_importance(
    best_pipe: Pipeline,
    X_test: pd.DataFrame,
    out_path: Path,
    top_k: int = 12,
) -> None:
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]
    X_trans = prep.transform(X_test)
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in prep.get_feature_names_out()
    ]

    sample_n = min(300, X_trans.shape[0])
    X_sample = X_trans[:sample_n]

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_sample)
        shap_vals = explainer.shap_values(X_sample)
    else:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_sample)

    if isinstance(shap_vals, list):
        vals = np.asarray(shap_vals[1])
    else:
        vals = np.asarray(shap_vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]

    mean_abs = np.abs(vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-top_k:]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.barh(
        [feature_names[i] for i in top_idx],
        mean_abs[top_idx],
        color="#2b7bba",
    )
    ax.set_title(f"Top-{top_k} SHAP Feature Importance")
    ax.set_xlabel("mean(|SHAP value|)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    csv_path = download_telco_churn(ROOT / "data" / "telco_churn.csv")
    X, y = load_clean_data(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    feature_columns = list(X.columns)
    numeric_columns = list(X.select_dtypes(include=["number"]).columns)
    categorical_columns = list(X.select_dtypes(exclude=["number"]).columns)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "lightgbm": LGBMClassifier(random_state=42, class_weight="balanced", verbose=-1),
        "catboost": CatBoostClassifier(
            random_state=42, auto_class_weights="Balanced", verbose=0
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fitted_pipes: dict[str, Pipeline] = {}

    for name, clf in candidates.items():
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(numeric_columns, categorical_columns)),
                ("clf", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
        }
        curves[name] = (y_test.to_numpy(), y_prob)
        fitted_pipes[name] = pipe
        print(f"{name}: {metrics[name]}")

    best_model_name = max(metrics.keys(), key=lambda m: metrics[m]["roc_auc"])
    best_pipe = fitted_pipes[best_model_name]

    artifacts_dir = ROOT / "artifacts"
    plots_dir = ROOT / "plots"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": best_pipe,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "best_model_name": best_model_name,
        "model_version": "v1.0",
        "threshold": 0.5,
    }
    joblib.dump(bundle, artifacts_dir / "best_model.joblib")

    summary = {
        "best_model": best_model_name,
        "model_version": "v1.0",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "models": metrics,
    }
    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_model_comparison(metrics, plots_dir / "model_comparison.png")
    plot_roc_pr_curves(curves, metrics, plots_dir / "roc_pr_curves.png")
    plot_shap_importance(best_pipe, X_test, plots_dir / "shap_importance.png", top_k=12)

    print(f"Best model: {best_model_name} (roc_auc={metrics[best_model_name]['roc_auc']})")


if __name__ == "__main__":
    main()
