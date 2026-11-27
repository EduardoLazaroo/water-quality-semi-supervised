"""Geração dos gráficos de análise exploratória e dos resultados experimentais."""

from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["xtick.labelsize"] = 9.5
plt.rcParams["ytick.labelsize"] = 9.5
plt.rcParams["legend.fontsize"] = 9.5
plt.rcParams["figure.titlesize"] = 12.5

MODEL_ORDER = [
    "Baseline_LogisticRegression",
    "SelfTraining",
    "LabelSpreading",
]

COLOR_PALETTE = {
    "Baseline_LogisticRegression": "#1f77b4",
    "SelfTraining": "#2ca02c",
    "LabelSpreading": "#d62728",
}

MODEL_LABELS = {
    "Baseline_LogisticRegression": "Baseline (Regressão Logística)",
    "SelfTraining": "Self-Training (Regressão Logística)",
    "LabelSpreading": "Label Spreading (k-NN, k=7)",
}


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%".replace(".", ",")


def plot_missing_values(df: pd.DataFrame, output_path: str) -> None:
    """Gera gráfico de barras com quantidade e percentual de valores ausentes."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        return

    missing_pct = (missing / len(df)) * 100

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    bars = ax.bar(
        missing.index,
        missing.values,
        color="#3498db",
        edgecolor="#2980b9",
        width=0.52,
    )

    for bar, pct in zip(bars, missing_pct):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + missing.max() * 0.025,
            f"{_fmt_int(int(yval))} ({_fmt_pct(pct)})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#2c3e50",
        )

    ax.set_title(
        f"Valores ausentes por atributo (N = {_fmt_int(len(df))})",
        pad=12,
        fontweight="bold",
    )
    ax.set_ylabel("Registros ausentes")
    ax.set_xlabel("Atributo")
    ax.set_ylim(0, missing.max() * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame, output_path: str) -> None:
    """Gera gráfico de barras com a distribuição da variável-alvo Potability."""
    counts = df["Potability"].value_counts().sort_index()
    pcts = df["Potability"].value_counts(normalize=True).sort_index() * 100
    labels = ["Não potável (0)", "Potável (1)"]
    colors = ["#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
    bars = ax.bar(
        labels,
        counts.values,
        color=colors,
        edgecolor="#333333",
        width=0.48,
        alpha=0.88,
    )

    for bar, pct in zip(bars, pcts):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + counts.max() * 0.02,
            f"{_fmt_int(int(yval))} ({_fmt_pct(pct)})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("Distribuição da variável-alvo (Potability)", pad=12, fontweight="bold")
    ax.set_ylabel("Quantidade de amostras")
    ax.set_ylim(0, counts.max() * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_matrix(df: pd.DataFrame, output_path: str) -> None:
    """Gera mapa de calor da matriz de correlação de Pearson."""
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(8.2, 6.6), dpi=300)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.2,
        vmax=0.2,
        linewidths=0.5,
        cbar_kws={"label": "Correlação de Pearson (r)"},
        ax=ax,
    )
    ax.set_title("Matriz de correlação de Pearson", pad=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_vs_ratio(
    summary_df: pd.DataFrame,
    metric_name: str,
    metric_title: str,
    output_path: str,
) -> None:
    """Gera gráfico de média e desvio-padrão de uma métrica por proporção de rótulos."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)

    mean_col = f"{metric_name}_mean"
    std_col = f"{metric_name}_std"
    proportions = sorted(summary_df["proportion_pct"].unique().tolist())

    for model_name in MODEL_ORDER:
        group = summary_df[summary_df["model"] == model_name].sort_values(
            "proportion_pct"
        )
        if group.empty:
            continue

        ax.errorbar(
            group["proportion_pct"].values,
            group[mean_col].values,
            yerr=group[std_col].values,
            label=MODEL_LABELS.get(model_name, model_name),
            color=COLOR_PALETTE.get(model_name, "#333333"),
            marker="o",
            markersize=6,
            capsize=4,
            capthick=1.5,
            linewidth=2,
            alpha=0.9,
        )

    ax.set_title(
        f"{metric_title} por proporção de dados rotulados\n(média ± desvio-padrão em 5 sementes)",
        pad=10,
        fontweight="bold",
        fontsize=11.5,
    )
    ax.set_xlabel("Proporção de exemplos rotulados no treino (%)")
    ax.set_ylabel(metric_title)
    ax.set_xticks(proportions)
    ax.set_xticklabels([f"{p}%" for p in proportions])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_comparative_confusion_matrices(
    cm_records: Dict[str, Any],
    prop_pct: int,
    output_path: str,
    target_seed: int = 42,
) -> None:
    """Gera matrizes de confusão lado a lado para os três modelos em um cenário."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)

    for idx, model_name in enumerate(MODEL_ORDER):
        key = f"{model_name}_prop{prop_pct}_seed{target_seed}"
        if key not in cm_records:
            continue

        cm = np.array(cm_records[key]["confusion_matrix"])
        ax = axes[idx]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
        )
        ax.set_title(
            MODEL_LABELS.get(model_name, model_name),
            fontsize=10.5,
            pad=10,
            fontweight="bold",
        )
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real" if idx == 0 else "")
        ax.set_xticklabels(["Não potável (0)", "Potável (1)"])
        ax.set_yticklabels(["Não potável (0)", "Potável (1)"] if idx == 0 else ["", ""])

    fig.suptitle(
        f"Matrizes de confusão — {prop_pct}% de rótulos (semente {target_seed})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pseudolabel_evolution(summary_df: pd.DataFrame, output_path: str) -> None:
    """Gera gráfico da média de pseudorrótulos incorporados pelo Self-Training."""
    st_df = summary_df[summary_df["model"] == "SelfTraining"].sort_values(
        "proportion_pct"
    )
    means = st_df["pseudolabels_mean"].values
    stds = st_df["pseudolabels_std"].values
    # Impede barra de erro inferior negativa, pois contagens são >= 0.
    lower_err = np.minimum(means, stds)

    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=300)
    bars = ax.bar(
        [f"{p}%" for p in st_df["proportion_pct"]],
        means,
        yerr=[lower_err, stds],
        capsize=4,
        color="#27ae60",
        edgecolor="#1e8449",
        width=0.5,
        alpha=0.85,
        error_kw={"ecolor": "#1f2933", "elinewidth": 1.4},
    )

    max_top = float(np.max(means + stds))
    for bar, mean_val, std_val in zip(bars, means, stds):
        label_y = mean_val + std_val + max_top * 0.025
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            label_y,
            _fmt_int(int(round(mean_val))),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1f2933",
        )

    ax.set_title(
        "Pseudorrótulos incorporados no Self-Training (limiar = 0,75)",
        pad=12,
        fontweight="bold",
        fontsize=11.5,
    )
    ax.set_xlabel("Proporção inicial de rótulos no treino")
    ax.set_ylabel("Média de pseudorrótulos adicionados")
    ax.set_ylim(0, max_top * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
