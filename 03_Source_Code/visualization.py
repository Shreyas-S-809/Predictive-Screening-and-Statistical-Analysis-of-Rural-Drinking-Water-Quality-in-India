"""Visualization suite for Statistical Analysis, EDA, Feature Selection, and Model Evaluation.

Generates high-resolution (300 DPI) plots saved to `04_Visualizations/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from data_preprocessing import compute_bis_wqi, get_project_root
from model_training import run_training_and_evaluation


NAVY = "#182A4C"
TEAL = "#008789"
ORANGE = "#E2852D"
CORAL = "#C0392B"
SLATE = "#646F7E"
SAFE_COLOR = "#008789"
CONTAM_COLOR = "#D95F02"


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D0D7DE",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def plot_histograms(df_clean: pd.DataFrame, out_dir: Path) -> None:
    """Create 2x3 histogram grid of key water quality parameters with BIS thresholds."""
    _set_style()
    specs = [
        ("ph", "pH Distribution", [(6.5, "BIS Min (6.5)", TEAL), (8.5, "BIS Max (8.5)", CORAL)]),
        ("tds_mg_l", "Total Dissolved Solids (mg/L)", [(500, "Acceptable (500)", TEAL), (2000, "Permissible (2000)", CORAL)]),
        ("turbidity_ntu", "Turbidity (NTU)", [(1.0, "Acceptable (1.0)", TEAL), (5.0, "Permissible (5.0)", CORAL)]),
        ("fluoride_mg_l", "Fluoride (mg/L)", [(1.0, "Acceptable (1.0)", TEAL), (1.5, "Permissible (1.5)", CORAL)]),
        ("nitrate_mg_l", "Nitrate (mg/L)", [(45.0, "BIS Limit (45.0)", CORAL)]),
        ("iron_mg_l", "Iron (mg/L)", [(1.0, "BIS Limit (1.0)", CORAL)]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    for ax, (col, title, vlines) in zip(axes.ravel(), specs):
        sns.histplot(
            data=df_clean,
            x=col,
            hue="contamination_status",
            bins=36,
            kde=True,
            stat="density",
            common_norm=False,
            palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
            alpha=0.45,
            ax=ax,
        )
        for val, lbl, clr in vlines:
            ax.axvline(val, color=clr, linestyle="--", linewidth=1.6, label=lbl)
        ax.set_title(title, color=NAVY)
        ax.set_xlabel(col)
        ax.legend(fontsize=7.5, frameon=True)

    fig.suptitle(
        "Distribution of Key Physico-Chemical Parameters vs. BIS IS 10500:2012 Thresholds (n = 15,000)",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "histograms.png", dpi=300)
    plt.close(fig)


def plot_boxplots(df_clean: pd.DataFrame, out_dir: Path) -> None:
    """Create multi-panel box plots comparing Safe vs Contaminated and state-wise spread."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # Panel 1: TDS across Safe vs Contaminated
    sns.boxplot(
        data=df_clean,
        x="contamination_status",
        y="tds_mg_l",
        hue="contamination_status",
        palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].axhline(500, color=TEAL, linestyle="--", linewidth=1.3, label="Acceptable (500)")
    axes[0, 0].axhline(2000, color=CORAL, linestyle="--", linewidth=1.3, label="Permissible (2000)")
    axes[0, 0].set_title("TDS (mg/L) by Contamination Status", color=NAVY)
    axes[0, 0].legend(fontsize=8)

    # Panel 2: Turbidity by Source Type
    sns.boxplot(
        data=df_clean,
        x="source_type",
        y="turbidity_ntu",
        hue="contamination_status",
        palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Turbidity (NTU) by Source Type & Status", color=NAVY)
    axes[0, 1].tick_params(axis="x", rotation=18)
    axes[0, 1].set_ylim(0, 16)

    # Panel 3: Fluoride by Top States
    top_states_fl = ["Rajasthan", "Madhya Pradesh", "Karnataka", "Uttar Pradesh", "Tamil Nadu", "Bihar"]
    sns.boxplot(
        data=df_clean[df_clean["state_name"].isin(top_states_fl)],
        x="state_name",
        y="fluoride_mg_l",
        color=ORANGE,
        ax=axes[1, 0],
    )
    axes[1, 0].axhline(1.5, color=CORAL, linestyle="--", linewidth=1.5, label="BIS Limit (1.5 mg/L)")
    axes[1, 0].set_title("Fluoride (mg/L) Distribution Across Selected States", color=NAVY)
    axes[1, 0].tick_params(axis="x", rotation=18)
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Arsenic across key alluvial vs other states
    top_states_as = ["West Bengal", "Bihar", "Assam", "Uttar Pradesh", "Odisha", "Karnataka"]
    sns.boxplot(
        data=df_clean[df_clean["state_name"].isin(top_states_as)],
        x="state_name",
        y="arsenic_mg_l",
        color=NAVY,
        ax=axes[1, 1],
    )
    axes[1, 1].axhline(0.01, color=CORAL, linestyle="--", linewidth=1.5, label="BIS Limit (0.01 mg/L)")
    axes[1, 1].set_title("Arsenic (mg/L) Distribution Across Key States", color=NAVY)
    axes[1, 1].tick_params(axis="x", rotation=18)
    axes[1, 1].set_ylim(0, 0.04)
    axes[1, 1].legend(fontsize=8)

    fig.suptitle(
        "Box Plot Comparison of Key Water Quality Parameters, Outliers, and Regional Spread",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "boxplots.png", dpi=300)
    plt.close(fig)


def plot_scatterplots(df_clean: pd.DataFrame, out_dir: Path) -> None:
    """Create 2x2 scatter plots revealing geochemical and microbiological relationships."""
    _set_style()
    sample_df = df_clean.sample(n=min(3500, len(df_clean)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # 1. TDS vs Total Hardness
    sns.scatterplot(
        data=sample_df,
        x="tds_mg_l",
        y="hardness_mg_l",
        hue="contamination_status",
        palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
        alpha=0.45,
        s=22,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("TDS vs. Total Hardness (Strong Mineral Coupling)", color=NAVY)

    # 2. TDS vs Chloride
    sns.scatterplot(
        data=sample_df,
        x="tds_mg_l",
        y="chloride_mg_l",
        hue="contamination_status",
        palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
        alpha=0.45,
        s=22,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("TDS vs. Chloride Concentration", color=NAVY)

    # 3. pH vs Fluoride
    sns.scatterplot(
        data=sample_df,
        x="ph",
        y="fluoride_mg_l",
        hue="contamination_status",
        palette={"Safe": SAFE_COLOR, "Contaminated": CONTAM_COLOR},
        alpha=0.45,
        s=22,
        ax=axes[1, 0],
    )
    axes[1, 0].axhline(1.5, color=CORAL, linestyle="--", linewidth=1.3, label="Fluoride Limit (1.5)")
    axes[1, 0].set_xlim(5.2, 9.6)
    axes[1, 0].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[1, 0].set_title("pH vs. Fluoride (Alkaline Dissolution Trend)", color=NAVY)

    # 4. Turbidity vs Nitrate colored by Season
    sns.scatterplot(
        data=sample_df,
        x="turbidity_ntu",
        y="nitrate_mg_l",
        hue="season",
        alpha=0.50,
        s=22,
        ax=axes[1, 1],
    )
    axes[1, 1].axhline(45.0, color=CORAL, linestyle="--", linewidth=1.3, label="Nitrate Limit (45)")
    axes[1, 1].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[1, 1].set_title("Turbidity vs. Nitrate Across Seasons", color=NAVY)

    fig.suptitle(
        "Bivariate Relationships Among Water Quality Parameters (Stratified Sample n = 3,500)",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "scatterplots.png", dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(df_clean: pd.DataFrame, out_dir: Path) -> None:
    """Create Pearson correlation heatmap for all numerical water quality parameters."""
    _set_style()
    cols = [
        "source_depth_m",
        "ph",
        "tds_mg_l",
        "turbidity_ntu",
        "hardness_mg_l",
        "alkalinity_mg_l",
        "chloride_mg_l",
        "nitrate_mg_l",
        "fluoride_mg_l",
        "iron_mg_l",
        "arsenic_mg_l",
        "residual_chlorine_mg_l",
        "ecoli_mpn_100ml",
        "is_contaminated",
    ]
    corr = df_clean[cols].corr()
    fig, ax = plt.subplots(figsize=(12.5, 10.0))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.8,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Matrix of Hydrogeological & Water Quality Parameters",
        fontsize=13.5,
        color=NAVY,
        pad=14,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=300)
    plt.close(fig)


def plot_state_and_source_analysis(df_clean: pd.DataFrame, out_dir: Path) -> None:
    """Create regional & source-type contamination rate analysis chart."""
    _set_style()
    df_tmp = df_clean.copy()
    df_tmp["wqi_score"] = compute_bis_wqi(df_tmp)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # 1. State contamination rate
    st_df = (
        df_tmp.groupby("state_name")["is_contaminated"]
        .mean()
        .mul(100)
        .sort_values(ascending=True)
    )
    colors_st = [CORAL if v >= 45 else (ORANGE if v >= 30 else TEAL) for v in st_df.values]
    axes[0].barh(st_df.index, st_df.values, color=colors_st)
    for idx, val in enumerate(st_df.values):
        axes[0].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, 82)
    axes[0].set_title("Contamination Rate (%) by State", color=NAVY)
    axes[0].set_xlabel("Contaminated Samples (%)")

    # 2. Source Type contamination rate
    src_df = (
        df_tmp.groupby("source_type")["is_contaminated"]
        .mean()
        .mul(100)
        .sort_values(ascending=True)
    )
    axes[1].barh(src_df.index, src_df.values, color=NAVY)
    for idx, val in enumerate(src_df.values):
        axes[1].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0, 82)
    axes[1].set_title("Contamination Rate (%) by Source Type", color=NAVY)
    axes[1].set_xlabel("Contaminated Samples (%)")

    # 3. Seasonal contamination rate
    season_order = ["Pre-Monsoon", "Monsoon", "Post-Monsoon", "Winter"]
    seas_df = df_tmp.groupby("season")["is_contaminated"].mean().mul(100).reindex(season_order)
    axes[2].bar(seas_df.index, seas_df.values, color=[ORANGE, CORAL, TEAL, NAVY], width=0.55)
    for idx, val in enumerate(seas_df.values):
        axes[2].text(idx, val + 1.2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 62)
    axes[2].set_title("Seasonal Contamination Pattern", color=NAVY)
    axes[2].set_ylabel("Contaminated Samples (%)")
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle(
        "Spatial, Infrastructure, and Seasonal Risk Drivers in JJM Water Quality Testing",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "state_contamination_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(results: Dict[str, object], out_dir: Path) -> None:
    """Plot Mutual Information feature selection scores and Permutation Importance."""
    _set_style()
    mi_df = results["feature_scores_df"].head(12).sort_values("mutual_information", ascending=True)
    perm_df = results["perm_df"].head(12).sort_values("perm_importance_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    axes[0].barh(mi_df["feature"], mi_df["mutual_information"], color=TEAL)
    axes[0].set_title("Top 12 Features by Mutual Information (Task 5)", color=NAVY)
    axes[0].set_xlabel("Mutual Information Score")

    axes[1].barh(
        perm_df["feature"],
        perm_df["perm_importance_mean"],
        xerr=perm_df["perm_importance_std"],
        color=NAVY,
        ecolor=ORANGE,
        capsize=3,
    )
    axes[1].set_title(f"Permutation Importance ({results['best_model_name']})", color=NAVY)
    axes[1].set_xlabel("Mean Test ROC-AUC Decrease")

    fig.suptitle(
        "Feature Selection & Interpretability (Rapid Field Predictors Only — Zero Lab Leakage)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "feature_importance.png", dpi=300)
    plt.close(fig)


def plot_model_evaluation(results: Dict[str, object], out_dir: Path) -> None:
    """Generate model comparison bar chart + confusion matrix & ROC/PR curves."""
    _set_style()
    metrics_df = results["metrics_df"]

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    plot_cols = ["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC"]
    melted = metrics_df.melt(id_vars="Model", value_vars=plot_cols, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].str.replace("Test_", "", regex=False)
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=[NAVY, TEAL, ORANGE, SLATE],
        ax=ax,
    )
    ax.set_ylim(0.48, 0.98)
    ax.set_title("Classification Performance Comparison Across Candidate Models (Test Set, n = 3,000)", color=NAVY, pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=True, fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Confusion Matrix + ROC Curves + PR Curves
    y_test = results["y_test"]
    preds = results["predictions"]
    best_name = str(results["best_model_name"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: Confusion Matrix of Best Model
    cm = preds[best_name]["cm"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Safe (0)", "Contaminated (1)"],
        yticklabels=["Safe (0)", "Contaminated (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix: {best_name}", color=NAVY)
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")

    # Panel 2: ROC Curves
    palette_map = {
        "Hist Gradient Boosting": CORAL,
        "Random Forest": TEAL,
        "Decision Tree": ORANGE,
        "Logistic Regression": NAVY,
    }
    for name, d in preds.items():
        fpr, tpr, _ = roc_curve(y_test, d["y_prob"])
        roc_val = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, lw=2.1, color=palette_map.get(name, SLATE), label=f"{name} (AUC={roc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[1].set_title("ROC Curves Comparison", color=NAVY)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)

    # Panel 3: Precision-Recall Curves
    for name, d in preds.items():
        prec, rec, _ = precision_recall_curve(y_test, d["y_prob"])
        pr_val = average_precision_score(y_test, d["y_prob"])
        axes[2].plot(rec, prec, lw=2.1, color=palette_map.get(name, SLATE), label=f"{name} (AP={pr_val:.3f})")
    baseline = float(np.mean(y_test))
    axes[2].axhline(baseline, color="gray", linestyle="--", lw=1.0, label=f"Baseline ({baseline:.2f})")
    axes[2].set_title("Precision-Recall Curves", color=NAVY)
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "Task 7 Model Evaluation Diagnostics — Discrimination, Calibration & Error Breakdown",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "confusion_matrix_roc.png", dpi=300)
    plt.close(fig)


def generate_all_visualizations() -> None:
    root = get_project_root()
    clean_path = root / "01_Dataset" / "cleaned_dataset.csv"
    out_dir = root / "04_Visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(clean_path)
    plot_histograms(df_clean, out_dir)
    plot_boxplots(df_clean, out_dir)
    plot_scatterplots(df_clean, out_dir)
    plot_correlation_heatmap(df_clean, out_dir)
    plot_state_and_source_analysis(df_clean, out_dir)

    results = run_training_and_evaluation(save_outputs=True)
    plot_feature_importance(results, out_dir)
    plot_model_evaluation(results, out_dir)
    print(f"Generated all 8 visualizations in {out_dir}")


if __name__ == "__main__":
    generate_all_visualizations()
