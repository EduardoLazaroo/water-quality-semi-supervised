"""Definição dos classificadores avaliados no experimento."""

from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier


def get_baseline_model(random_state: int = 42) -> LogisticRegression:
    """Retorna a Regressão Logística usada como baseline supervisionado."""
    return LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver="lbfgs",
        class_weight=None,
    )


def get_self_training_model(
    threshold: float = 0.75,
    max_iter: int = 10,
    random_state: int = 42,
) -> SelfTrainingClassifier:
    """Retorna o SelfTrainingClassifier com Regressão Logística como estimador base."""
    base_estimator = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver="lbfgs",
    )
    return SelfTrainingClassifier(
        estimator=base_estimator,
        threshold=threshold,
        criterion="threshold",
        max_iter=max_iter,
        verbose=False,
    )


def get_label_spreading_model(
    kernel: str = "knn",
    n_neighbors: int = 7,
    alpha: float = 0.8,
    max_iter: int = 50,
    gamma: float = 1.0,
) -> LabelSpreading:
    """Retorna o LabelSpreading configurado com grafo k-NN (padrão) ou kernel RBF."""
    kwargs = {"n_neighbors": n_neighbors} if kernel == "knn" else {"gamma": gamma}

    return LabelSpreading(
        kernel=kernel,
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-3,
        **kwargs,
    )
