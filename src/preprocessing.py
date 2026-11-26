"""
Preprocessing and experimental data partitioning module.
Strictly adheres to semi-supervised protocol avoiding data leakage.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Splits dataframe into train and test sets with stratification on target.
    
    Parameters
    ----------
    df : pd.DataFrame
        Clean or validated dataframe.
    test_size : float
        Proportion of dataset for test set (default 0.20).
    random_state : int
        Seed for reproducibility.
        
    Returns
    -------
    X_train_raw, X_test_raw, y_train, y_test, feature_names
    """
    feature_names = [col for col in df.columns if col != 'Potability']
    X = df[feature_names].values
    y = df['Potability'].values.astype(int)
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train_raw, X_test_raw, y_train, y_test, feature_names


def fit_and_transform_pipeline(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, SimpleImputer, StandardScaler]:
    """
    Fits median imputation and standard scaling EXCLUSIVELY on training data,
    then transforms both train and test partitions to prevent data leakage.
    
    Parameters
    ----------
    X_train_raw : np.ndarray
        Raw training features.
    X_test_raw : np.ndarray
        Raw testing features.
        
    Returns
    -------
    X_train_scaled, X_test_scaled, imputer, scaler
    """
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_train_scaled = scaler.fit_transform(X_train_imp)
    
    X_test_imp = imputer.transform(X_test_raw)
    X_test_scaled = scaler.transform(X_test_imp)
    
    return X_train_scaled, X_test_scaled, imputer, scaler


def create_semi_supervised_scenario(
    y_train: np.ndarray,
    labeled_ratio: float,
    random_state: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a semi-supervised scenario from y_train by masking a portion of labels as -1.
    Ensures stratified preservation of class ratios in the labeled subset.
    
    Parameters
    ----------
    y_train : np.ndarray
        Ground-truth labels for training instances.
    labeled_ratio : float
        Fraction of training data to keep labeled (e.g. 0.05, 0.10, 0.20, 0.40).
    random_state : int
        Random seed for the sampling step.
        
    Returns
    -------
    y_semi : np.ndarray
        Labels array where unlabeled instances have value -1.
    labeled_mask : np.ndarray (bool)
        Boolean mask indicating which instances are labeled.
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(y_train)
    labeled_mask = np.zeros(n_samples, dtype=bool)
    
    # Stratified selection for each class
    for class_val in np.unique(y_train):
        class_indices = np.where(y_train == class_val)[0]
        n_class = len(class_indices)
        n_labeled_c = int(np.round(labeled_ratio * n_class))
        n_labeled_c = max(1, min(n_labeled_c, n_class))  # ensure at least 1 per class
        
        selected_idx = rng.choice(class_indices, size=n_labeled_c, replace=False)
        labeled_mask[selected_idx] = True
        
    y_semi = np.full(n_samples, fill_value=-1, dtype=int)
    y_semi[labeled_mask] = y_train[labeled_mask]
    
    return y_semi, labeled_mask
