"""Leitura e validação básica do dataset Water Potability."""

import os
from typing import List

import pandas as pd

EXPECTED_COLUMNS: List[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
    "Potability",
]


def load_and_validate_data(filepath: str) -> pd.DataFrame:
    """Carrega o CSV e verifica colunas esperadas e validade do alvo."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Arquivo de dados não encontrado em: '{filepath}'")

    df = pd.read_csv(filepath)

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes no dataset: {missing_cols}")

    if df["Potability"].isna().any():
        raise ValueError("A coluna alvo 'Potability' contém valores ausentes.")

    unique_targets = set(df["Potability"].unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            f"Valores inválidos em 'Potability': {unique_targets}. Esperado: {{0, 1}}."
        )

    return df
