"""
Master script to execute the semi-supervised learning experiment on Water Quality dataset.
Generates all datasets, executes 60 benchmark runs, exports tables, and renders figures.
"""

import os
import json
import pandas as pd
import numpy as np

from src.data_loader import load_and_validate_data
from src.preprocessing import split_train_test, fit_and_transform_pipeline
from src.experiment import run_full_benchmark, LABEL_PROPORTIONS, SEEDS
from src.statistical_analysis import build_paired_comparisons
from src.visualization import (
    plot_missing_values,
    plot_class_distribution,
    plot_correlation_matrix,
    plot_metric_vs_ratio,
    plot_comparative_confusion_matrices,
    plot_pseudolabel_evolution
)

def main():
    print("=" * 70)
    print("INICIANDO EXPERIMENTO DE APRENDIZADO SEMISSUPERVISIONADO: QUALIDADE DA ÁGUA")
    print("=" * 70)

    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    data_path = os.path.join("data", "water_potability.csv")

    print("\n[1/5] Carregando e validando o dataset...")
    df = load_and_validate_data(data_path)
    print(f" -> Sucesso: {df.shape[0]} instâncias e {df.shape[1]} atributos carregados.")
    print(f" -> Distribuição original da classe Potability: {dict(df['Potability'].value_counts())}")

    print("\n[2/5] Gerando visualizações de Análise Exploratória (EDA)...")
    plot_missing_values(df, os.path.join("figures", "eda_missing_values.png"))
    plot_class_distribution(df, os.path.join("figures", "eda_class_distribution.png"))
    plot_correlation_matrix(df, os.path.join("figures", "eda_correlation_matrix.png"))
    print(" -> Gráficos de EDA salvos em ./figures/")

    print("\n[3/5] Executando partição treino/teste estratificada (80/20) e pré-processamento...")
    X_train_raw, X_test_raw, y_train, y_test, feature_names = split_train_test(
        df, test_size=0.2, random_state=42
    )
    print(f" -> Conjunto de Treino: {len(y_train)} amostras (Classes: {dict(pd.Series(y_train).value_counts())})")
    print(f" -> Conjunto de Teste: {len(y_test)} amostras (Classes: {dict(pd.Series(y_test).value_counts())})")

    X_train_scaled, X_test_scaled, imputer, scaler = fit_and_transform_pipeline(
        X_train_raw, X_test_raw
    )
    print(" -> Imputação pela mediana e StandardScaler ajustados exclusivamente no treino.")

    print(f"\n[4/5] Executando 60 rodadas experimentais (4 proporções x 5 sementes x 3 modelos)...")
    print(f" -> Proporções: {[f'{int(p*100)}%' for p in LABEL_PROPORTIONS]}")
    print(f" -> Sementes: {SEEDS}")

    detailed_df, summary_df, cm_records = run_full_benchmark(
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test,
        label_proportions=LABEL_PROPORTIONS,
        seeds=SEEDS,
        ls_kernel='knn',
        ls_neighbors=7,
        ls_alpha=0.8,
        st_threshold=0.75
    )

    detailed_df.to_csv(os.path.join("results", "experimental_runs_detailed.csv"), index=False)
    summary_df.to_csv(os.path.join("results", "experimental_summary_metrics.csv"), index=False)
    paired_comparisons_df = build_paired_comparisons(detailed_df)
    paired_comparisons_df.to_csv(
        os.path.join("results", "paired_macro_f1_comparisons.csv"), index=False
    )
    with open(os.path.join("results", "confusion_matrices_data.json"), "w", encoding="utf-8") as f:
        json.dump(cm_records, f, indent=2)

    print(" -> Dados detalhados salvos em ./results/experimental_runs_detailed.csv")
    print(" -> Tabela consolidada salva em ./results/experimental_summary_metrics.csv")
    print(" -> Comparações pareadas salvas em ./results/paired_macro_f1_comparisons.csv")

    print("\n[5/5] Gerando gráficos comparativos de desempenho e matrizes de confusão...")
    plot_metric_vs_ratio(
        summary_df,
        metric_name="macro_f1",
        metric_title="Macro-F1 Score",
        output_path=os.path.join("figures", "experiment_macro_f1_vs_labeled_ratio.png")
    )
    plot_metric_vs_ratio(
        summary_df,
        metric_name="balanced_acc",
        metric_title="Acurácia Balanceada",
        output_path=os.path.join("figures", "experiment_balanced_accuracy_vs_labeled_ratio.png")
    )
    plot_comparative_confusion_matrices(
        cm_records,
        prop_pct=5,
        output_path=os.path.join("figures", "confusion_matrices_5_percent.png"),
        target_seed=42
    )
    plot_comparative_confusion_matrices(
        cm_records,
        prop_pct=40,
        output_path=os.path.join("figures", "confusion_matrices_40_percent.png"),
        target_seed=42
    )
    plot_pseudolabel_evolution(
        summary_df,
        output_path=os.path.join("figures", "pseudolabels_added_evolution.png")
    )
    print(" -> Todos os gráficos comparativos foram gerados com sucesso!")

    print("\n" + "=" * 70)
    print("TABELA RESUMO CONSOLIDADA DOS RESULTADOS EXPERIMENTAIS")
    print("=" * 70)
    print(
        summary_df[
            [
                "model",
                "proportion_pct",
                "macro_f1_mean",
                "macro_f1_std",
                "balanced_acc_mean",
                "balanced_acc_std",
                "pseudolabels_mean"
            ]
        ].to_string(index=False)
    )
    print("=" * 70)
    print("EXPERIMENTO CONCLUÍDO COM SUCESSO!\n")

if __name__ == "__main__":
    main()
