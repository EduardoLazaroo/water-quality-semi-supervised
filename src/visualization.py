"""
Academic visualization module producing high-resolution figures for report and notebook.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, Any, List

# Setting clean academic aesthetic
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 13

COLOR_PALETTE = {
    "Baseline_LogisticRegression": "#1f77b4",  # Blue
    "SelfTraining": "#2ca02c",                 # Green
    "LabelSpreading": "#d62728"                # Red/Coral
}

MODEL_LABELS = {
    "Baseline_LogisticRegression": "Baseline (Regressão Logística)",
    "SelfTraining": "Self-Training (Regressão Logística)",
    "LabelSpreading": "Label Spreading (k-NN, k=7)"
}

def plot_missing_values(df: pd.DataFrame, output_path: str):
    """Plots bar chart of missing values count and percentage."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    
    if missing.empty:
        return

    missing_pct = (missing / len(df)) * 100
    
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    bars = ax.bar(missing.index, missing.values, color="#3498db", edgecolor="#2980b9", width=0.55)
    
    for bar, pct in zip(bars, missing_pct):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 15,
                f'{int(yval)} ({pct:.1f}%)',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='#2c3e50')
                
    ax.set_title("Valores Ausentes por Atributo (Total N = 3.276)", pad=15, fontweight='bold')
    ax.set_ylabel("Quantidade de Registros Nulos")
    ax.set_xlabel("Atributos Físico-Químicos")
    ax.set_ylim(0, missing.max() * 1.18)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_class_distribution(df: pd.DataFrame, output_path: str):
    """Plots target variable class distribution."""
    counts = df['Potability'].value_counts().sort_index()
    pcts = df['Potability'].value_counts(normalize=True).sort_index() * 100
    labels = ['Não Potável (0)', 'Potável (1)']
    colors = ['#e74c3c', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='#333333', width=0.5, alpha=0.88)
    
    for bar, pct in zip(bars, pcts):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 30,
                f'{int(yval)} ({pct:.1f}%)',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
                
    ax.set_title("Distribuição da Variável-Alvo Potability", pad=15, fontweight='bold')
    ax.set_ylabel("Frequência Absoluta")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, output_path: str):
    """Plots Pearson correlation heatmap."""
    corr = df.corr()
    
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.2,
        vmax=0.2,
        linewidths=0.5,
        cbar_kws={'label': 'Coeficiente de Correlação Linear (r)'},
        ax=ax
    )
    ax.set_title("Matriz de Correlação de Pearson dos Atributos", pad=15, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_metric_vs_ratio(
    summary_df: pd.DataFrame,
    metric_name: str,
    metric_title: str,
    output_path: str
):
    """
    Plots metric mean with std dev error bars as function of labeled proportion.
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    
    mean_col = f"{metric_name}_mean"
    std_col = f"{metric_name}_std"
    
    proportions = [5, 10, 20, 40]
    
    for model_name, group in summary_df.groupby("model"):
        # Sort by proportion
        group = group.sort_values("proportion_pct")
        x = group["proportion_pct"].values
        y = group[mean_col].values
        yerr = group[std_col].values
        
        color = COLOR_PALETTE.get(model_name, "#333333")
        label = MODEL_LABELS.get(model_name, model_name)
        
        ax.errorbar(
            x, y, yerr=yerr,
            label=label,
            color=color,
            marker='o',
            markersize=6,
            capsize=4,
            capthick=1.5,
            linewidth=2,
            alpha=0.9
        )
        
    ax.set_title(f"Evolução do {metric_title} pela Proporção de Dados Rotulados (Média ± Desvio-Padrão)", pad=15, fontweight='bold')
    ax.set_xlabel("Proporção de Exemplos Rotulados no Treinamento (%)")
    ax.set_ylabel(metric_title)
    ax.set_xticks(proportions)
    ax.set_xticklabels([f"{p}%" for p in proportions])
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_comparative_confusion_matrices(
    cm_records: Dict[str, Any],
    prop_pct: int,
    output_path: str,
    target_seed: int = 42
):
    """
    Plots side-by-side confusion matrices for the three models at a specific proportion.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=300)
    
    models = ["Baseline_LogisticRegression", "SelfTraining", "LabelSpreading"]
    
    for idx, model_name in enumerate(models):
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
            annot_kws={"fontsize": 11, "fontweight": "bold"}
        )
        ax.set_title(MODEL_LABELS.get(model_name, model_name), fontsize=10.5, pad=10, fontweight='bold')
        ax.set_xlabel("Classe Prevista")
        ax.set_ylabel("Classe Real" if idx == 0 else "")
        ax.set_xticklabels(["Não Potável (0)", "Potável (1)"])
        ax.set_yticklabels(["Não Potável (0)", "Potável (1)"] if idx == 0 else ["", ""])
        
    fig.suptitle(f"Matrizes de Confusão Comparativas - Cenário com {prop_pct}% de Rótulos (Semente {target_seed})", fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def plot_pseudolabel_evolution(summary_df: pd.DataFrame, output_path: str):
    """
    Plots number of pseudo-labels incorporated by Self-Training across proportions.
    """
    st_df = summary_df[summary_df["model"] == "SelfTraining"].sort_values("proportion_pct")
    
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=300)
    bars = ax.bar(
        [f"{p}%" for p in st_df["proportion_pct"]],
        st_df["pseudolabels_mean"],
        yerr=st_df["pseudolabels_std"],
        capsize=4,
        color="#27ae60",
        edgecolor="#1e8449",
        width=0.5,
        alpha=0.85
    )
    
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 10,
                f'{int(round(yval))}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
                
    ax.set_title("Exemplos com Pseudorrótulos Incorporados (Self-Training, Limiar=0.75)", pad=15, fontweight='bold')
    ax.set_xlabel("Proporção Inicial de Rótulos no Treinamento")
    ax.set_ylabel("Média de Pseudorrótulos Adicionados")
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
