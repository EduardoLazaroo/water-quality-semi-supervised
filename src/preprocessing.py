"""Separação treino/teste, pré-processamento e mascaramento de rótulos."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Separa atributos e alvo em treino e teste de forma estratificada."""
    feature_names = [col for col in df.columns if col != "Potability"]
    X = df[feature_names].values
    y = df["Potability"].values.astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train_raw, X_test_raw, y_train, y_test, feature_names


def fit_and_transform_pipeline(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, SimpleImputer, StandardScaler]:
    """Ajusta imputação pela mediana e padronização somente no treino."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train_raw)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    X_test_imp = imputer.transform(X_test_raw)
    X_test_scaled = scaler.transform(X_test_imp)

    return X_train_scaled, X_test_scaled, imputer, scaler


def create_semi_supervised_scenario(
    y_train: np.ndarray,
    labeled_ratio: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mascara parte dos rótulos de treino como -1 mantendo estratificação por classe."""
    rng = np.random.RandomState(random_state)
    n_samples = len(y_train)
    labeled_mask = np.zeros(n_samples, dtype=bool)

    for class_val in np.unique(y_train):
        class_indices = np.where(y_train == class_val)[0]
        n_class = len(class_indices)
        n_labeled_c = int(np.round(labeled_ratio * n_class))
        n_labeled_c = max(1, min(n_labeled_c, n_class))

        selected_idx = rng.choice(class_indices, size=n_labeled_c, replace=False)
        labeled_mask[selected_idx] = True

    y_semi = np.full(n_samples, fill_value=-1, dtype=int)
    y_semi[labeled_mask] = y_train[labeled_mask]

    return y_semi, labeled_mask
