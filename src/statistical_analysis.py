"""Comparações pareadas entre métodos semissupervisionados e baseline."""

from math import comb, sqrt

import pandas as pd
from scipy.stats import t as student_t


def _binomial_probability(n: int, k: int) -> float:
    return comb(n, k) * (0.5 ** n)


def _two_sided_sign_test_pvalue(differences: pd.Series) -> float:
    """Calcula o p-valor exato bicaudal do teste de sinais, ignorando empates."""
    non_zero = differences[differences != 0]
    n_pairs = len(non_zero)
    if n_pairs == 0:
        return 1.0

    positive = int((non_zero > 0).sum())
    negative = int((non_zero < 0).sum())
    extreme = min(positive, negative)
    probability = sum(
        _binomial_probability(n_pairs, count) for count in range(extreme + 1)
    )
    return min(1.0, 2 * probability)


def build_paired_comparisons(
    detailed_df: pd.DataFrame,
    metric: str = "macro_f1",
) -> pd.DataFrame:
    """Compara cada técnica semissupervisionada ao baseline pareando por semente."""
    records = []
    methods = ["SelfTraining", "LabelSpreading"]

    for proportion_pct, group in detailed_df.groupby("proportion_pct"):
        baseline = group[group["model"] == "Baseline_LogisticRegression"].set_index(
            "seed"
        )[metric]

        for method in methods:
            candidate = group[group["model"] == method].set_index("seed")[metric]
            paired = pd.concat(
                [candidate.rename("candidate"), baseline.rename("baseline")],
                axis=1,
                join="inner",
            ).dropna()

            differences = paired["candidate"] - paired["baseline"]
            n_pairs = len(differences)
            mean_difference = float(differences.mean())

            if n_pairs >= 2:
                standard_error = float(differences.std(ddof=1) / sqrt(n_pairs))
                t_crit = float(student_t.ppf(0.975, df=n_pairs - 1))
                margin = t_crit * standard_error
            else:
                margin = 0.0

            records.append(
                {
                    "proportion_pct": proportion_pct,
                    "comparison": f"{method} vs Baseline",
                    "metric": metric,
                    "n_paired_runs": n_pairs,
                    "mean_difference": mean_difference,
                    "ci95_lower": mean_difference - margin,
                    "ci95_upper": mean_difference + margin,
                    "candidate_wins": int((differences > 0).sum()),
                    "baseline_wins": int((differences < 0).sum()),
                    "ties": int((differences == 0).sum()),
                    "sign_test_pvalue": _two_sided_sign_test_pvalue(differences),
                }
            )

    return pd.DataFrame(records)
