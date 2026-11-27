"""Executa o experimento completo, salva as tabelas em results/ e gera os gráficos em figures/."""

import json
import os

import pandas as pd

from src.data_loader import load_and_validate_data
from src.experiment import LABEL_PROPORTIONS, SEEDS, run_full_benchmark
from src.preprocessing import fit_and_transform_pipeline, split_train_test
from src.statistical_analysis import build_paired_comparisons
from src.visualization import (
    plot_class_distribution,
    plot_comparative_confusion_matrices,
    plot_correlation_matrix,
    plot_metric_vs_ratio,
    plot_missing_values,
    plot_pseudolabel_evolution,
)


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    data_path = os.path.join("data", "water_potability.csv")

    print("1/5 Carregando e validando dataset...")
    df = load_and_validate_data(data_path)
    class_counts = {int(k): int(v) for k, v in df["Potability"].value_counts().items()}
    print(f"    {df.shape[0]} amostras, {df.shape[1]} colunas | classes: {class_counts}")

    print("2/5 Gerando gráficos exploratórios...")
    plot_missing_values(df, os.path.join("figures", "eda_missing_values.png"))
    plot_class_distribution(df, os.path.join("figures", "eda_class_distribution.png"))
    plot_correlation_matrix(df, os.path.join("figures", "eda_correlation_matrix.png"))

    print("3/5 Separando treino/teste (80/20 estratificado) e ajustando pré-processamento...")
    X_train_raw, X_test_raw, y_train, y_test, _ = split_train_test(
        df, test_size=0.2, random_state=42
    )
    X_train_scaled, X_test_scaled, _, _ = fit_and_transform_pipeline(
        X_train_raw, X_test_raw
    )
    print(f"    Treino: {len(y_train)} | Teste: {len(y_test)}")

    print(
        f"4/5 Executando 60 avaliações "
        f"({[f'{int(p * 100)}%' for p in LABEL_PROPORTIONS]}, sementes={SEEDS})..."
    )
    detailed_df, summary_df, cm_records = run_full_benchmark(
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test,
        label_proportions=LABEL_PROPORTIONS,
        seeds=SEEDS,
        ls_kernel="knn",
        ls_neighbors=7,
        ls_alpha=0.8,
        st_threshold=0.75,
    )

    detailed_df.to_csv(
        os.path.join("results", "experimental_runs_detailed.csv"), index=False
    )
    summary_df.to_csv(
        os.path.join("results", "experimental_summary_metrics.csv"), index=False
    )
    paired_comparisons_df = build_paired_comparisons(detailed_df)
    paired_comparisons_df.to_csv(
        os.path.join("results", "paired_macro_f1_comparisons.csv"), index=False
    )
    with open(
        os.path.join("results", "confusion_matrices_data.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(cm_records, f, indent=2)

    print("5/5 Gerando gráficos dos resultados...")
    plot_metric_vs_ratio(
        summary_df,
        metric_name="macro_f1",
        metric_title="Macro-F1",
        output_path=os.path.join("figures", "experiment_macro_f1_vs_labeled_ratio.png"),
    )
    plot_metric_vs_ratio(
        summary_df,
        metric_name="balanced_acc",
        metric_title="Acurácia balanceada",
        output_path=os.path.join(
            "figures", "experiment_balanced_accuracy_vs_labeled_ratio.png"
        ),
    )
    plot_comparative_confusion_matrices(
        cm_records,
        prop_pct=5,
        output_path=os.path.join("figures", "confusion_matrices_5_percent.png"),
        target_seed=42,
    )
    plot_comparative_confusion_matrices(
        cm_records,
        prop_pct=40,
        output_path=os.path.join("figures", "confusion_matrices_40_percent.png"),
        target_seed=42,
    )
    plot_pseudolabel_evolution(
        summary_df,
        output_path=os.path.join("figures", "pseudolabels_added_evolution.png"),
    )

    print("\nResumo das métricas:")
    cols = [
        "model",
        "proportion_pct",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_acc_mean",
        "balanced_acc_std",
        "pseudolabels_mean",
    ]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
