"""
Model building and fitting module for Baseline, Self-Training, and Label Spreading.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading

def get_baseline_model(random_state: int = 42) -> LogisticRegression:
    """
    Instantiates baseline supervised Logistic Regression classifier.
    """
    return LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver='lbfgs',
        class_weight=None
    )


def get_self_training_model(
    threshold: float = 0.75,
    max_iter: int = 10,
    random_state: int = 42
) -> SelfTrainingClassifier:
    """
    Instantiates SelfTrainingClassifier with Logistic Regression base estimator.
    
    Parameters
    ----------
    threshold : float
        Prediction confidence probability threshold for pseudo-label inclusion.
    max_iter : int
        Maximum number of self-training iterations.
    random_state : int
        Seed for base estimator.
    """
    base_estimator = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver='lbfgs'
    )
    return SelfTrainingClassifier(
        estimator=base_estimator,
        threshold=threshold,
        criterion='threshold',
        max_iter=max_iter,
        verbose=False
    )


def get_label_spreading_model(
    kernel: str = 'knn',
    n_neighbors: int = 7,
    alpha: float = 0.8,
    max_iter: int = 50,
    gamma: float = 1.0
) -> LabelSpreading:
    """
    Instantiates Scikit-learn LabelSpreading classifier.
    
    Parameters
    ----------
    kernel : str
        'knn' or 'rbf'. 'knn' is preferred for multi-dimensional continuous
        attributes to maintain local topological sparsity and prevent distance decay.
    n_neighbors : int
        Number of nearest neighbors when kernel='knn'.
    alpha : float
        Clamping factor (0 < alpha < 1), balance between original labels and diffusion.
    max_iter : int
        Maximum number of diffusion iterations.
    gamma : float
        Kernel parameter if kernel='rbf'.
    """
    kwargs = {}
    if kernel == 'knn':
        kwargs['n_neighbors'] = n_neighbors
    else:
        kwargs['gamma'] = gamma

    return LabelSpreading(
        kernel=kernel,
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-3,
        **kwargs
    )
