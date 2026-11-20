"""Feature selection, model training, cross-validation, and evaluation pipeline.

Implements Task 5 (Feature Selection scoring), Task 6 (Machine Learning),
and Task 7 (Model Evaluation) for predicting JJM drinking water contamination
from rapid on-site field parameters and source metadata without target leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (
    engineer_features,
    get_ml_feature_lists,
    get_project_root,
)


RANDOM_STATE = 42


def load_featured_data(clean_path: Path | None = None) -> pd.DataFrame:
    if clean_path is None:
        clean_path = get_project_root() / "01_Dataset" / "cleaned_dataset.csv"
    df_clean = pd.read_csv(clean_path)
    return engineer_features(df_clean)


def build_preprocessor(
    numeric_features: List[str], categorical_features: List[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def compute_feature_selection_scores(df_feat: pd.DataFrame) -> pd.DataFrame:
    """Rank field + engineered features via Mutual Information and Random Forest impurity."""
    num_cols, cat_cols = get_ml_feature_lists()
    X = df_feat[num_cols + cat_cols].copy()
    y = df_feat["is_contaminated"].values

    X_encoded = X.copy()
    for c in cat_cols:
        X_encoded[c] = X_encoded[c].astype("category").cat.codes

    discrete_mask = [col in cat_cols or col in ("chlorine_deficit_flag", "is_shallow_source", "monsoon_shallow_risk") for col in X_encoded.columns]
    mi_scores = mutual_info_classif(
        X_encoded, y, discrete_features=discrete_mask, random_state=RANDOM_STATE
    )

    rf_probe = RandomForestClassifier(
        n_estimators=150, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_probe.fit(X_encoded, y)

    scores_df = pd.DataFrame(
        {
            "feature": list(X_encoded.columns),
            "feature_group": [
                "Categorical Metadata" if c in cat_cols else ("Engineered" if c not in num_cols[:8] else "Field Parameter")
                for c in X_encoded.columns
            ],
            "mutual_information": np.round(mi_scores, 4),
            "rf_importance": np.round(rf_probe.feature_importances_, 4),
        }
    ).sort_values("mutual_information", ascending=False).reset_index(drop=True)
    return scores_df


def build_candidate_models(
    numeric_features: List[str], categorical_features: List[str]
) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {}

    models["Logistic Regression"] = Pipeline(
        [
            ("prep", build_preprocessor(numeric_features, categorical_features)),
            ("clf", LogisticRegression(max_iter=1500, C=1.0, random_state=RANDOM_STATE)),
        ]
    )
    models["Decision Tree"] = Pipeline(
        [
            ("prep", build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                DecisionTreeClassifier(
                    max_depth=9, min_samples_leaf=25, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    models["Random Forest"] = Pipeline(
        [
            ("prep", build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=16,
                    min_samples_leaf=6,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    models["Hist Gradient Boosting"] = Pipeline(
        [
            ("prep", build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=260,
                    max_leaf_nodes=31,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return models


def run_training_and_evaluation(save_outputs: bool = True) -> Dict[str, object]:
    """Train all candidate models, evaluate on stratified 80/20 split + 5-fold CV."""
    root = get_project_root()
    df_feat = load_featured_data()
    num_cols, cat_cols = get_ml_feature_lists()

    X = df_feat[num_cols + cat_cols].copy()
    y = df_feat["is_contaminated"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = build_candidate_models(num_cols, cat_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    metrics_rows = []
    fitted_models: Dict[str, Pipeline] = {}
    predictions: Dict[str, Dict[str, np.ndarray]] = {}

    for name, pipe in models.items():
        cv_auc = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics_rows.append(
            {
                "Model": name,
                "CV_ROC_AUC_Mean": round(float(cv_auc.mean()), 4),
                "CV_ROC_AUC_Std": round(float(cv_auc.std()), 4),
                "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Test_Precision": round(float(precision_score(y_test, y_pred)), 4),
                "Test_Recall": round(float(recall_score(y_test, y_pred)), 4),
                "Test_F1": round(float(f1_score(y_test, y_pred)), 4),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )
        fitted_models[name] = pipe
        predictions[name] = {"y_pred": y_pred, "y_prob": y_prob, "cm": cm}

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        "Test_ROC_AUC", ascending=False
    ).reset_index(drop=True)

    best_model_name = str(metrics_df.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]

    # Permutation importance on raw input columns of X_test for interpretability
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "perm_importance_mean": np.round(perm.importances_mean, 4),
            "perm_importance_std": np.round(perm.importances_std, 4),
        }
    ).sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)

    feature_scores_df = compute_feature_selection_scores(df_feat)

    # Error analysis by state on best model
    test_eval_df = X_test.copy()
    test_eval_df["actual"] = y_test
    test_eval_df["predicted"] = predictions[best_model_name]["y_pred"]
    test_eval_df["pred_prob"] = np.round(predictions[best_model_name]["y_prob"], 4)
    test_eval_df["correct"] = (test_eval_df["actual"] == test_eval_df["predicted"]).astype(int)
    state_eval = (
        test_eval_df.groupby("state_name")
        .agg(
            test_samples=("actual", "count"),
            actual_contam_rate=("actual", "mean"),
            pred_contam_rate=("predicted", "mean"),
            accuracy=("correct", "mean"),
        )
        .round(4)
        .sort_values("accuracy", ascending=False)
    )

    if save_outputs:
        out_dir = root / "05_Model_Results"
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out_dir / "evaluation_metrics.csv", index=False)
        feature_scores_df.to_csv(out_dir / "feature_selection_scores.csv", index=False)
        perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)

        best_report = classification_report(
            y_test,
            predictions[best_model_name]["y_pred"],
            target_names=["Safe (0)", "Contaminated (1)"],
            digits=4,
        )
        lines = [
            "=========================================================================",
            "JJM WATER SOURCE WATER QUALITY - MACHINE LEARNING EVALUATION SUMMARY",
            "=========================================================================",
            f"Total Cleaned Records : {len(df_feat)}",
            f"Train / Test Split    : {len(X_train)} train / {len(X_test)} test (Stratified 80/20)",
            f"Features Used         : {len(num_cols)} numeric (8 field + 10 engineered) + {len(cat_cols)} categorical",
            "Leakage Guardrail     : Excluded nitrate, fluoride, iron, arsenic, ecoli & IDs from predictors",
            f"Best Performing Model : {best_model_name}",
            "",
            "--- Model Comparison Table ---",
            metrics_df.to_string(index=False),
            "",
            f"--- Detailed Classification Report ({best_model_name}) ---",
            best_report,
            f"--- Confusion Matrix ({best_model_name}) ---",
            f"TN={metrics_df.iloc[0]['TN']}  FP={metrics_df.iloc[0]['FP']}",
            f"FN={metrics_df.iloc[0]['FN']}  TP={metrics_df.iloc[0]['TP']}",
            "",
            "--- Top 12 Features by Permutation Importance (Test ROC-AUC Drop) ---",
            perm_df.head(12).to_string(index=False),
            "",
            "--- State-Wise Test Set Performance (Best Model) ---",
            state_eval.to_string(),
            "",
        ]
        (out_dir / "model_results.txt").write_text("\n".join(lines), encoding="utf-8")

    return {
        "df_feat": df_feat,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metrics_df": metrics_df,
        "feature_scores_df": feature_scores_df,
        "perm_df": perm_df,
        "state_eval": state_eval,
        "fitted_models": fitted_models,
        "predictions": predictions,
        "best_model_name": best_model_name,
    }


if __name__ == "__main__":
    results = run_training_and_evaluation(save_outputs=True)
    print("=== Model Evaluation Summary ===")
    print(results["metrics_df"].to_string(index=False))
    print(f"\nBest Model: {results['best_model_name']}")

