"""Statistical summaries for paired experimental runs."""

from math import sqrt

import pandas as pd


T_CRITICAL_95_N5 = 2.776


def _two_sided_sign_test_pvalue(differences: pd.Series) -> float:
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


def _binomial_probability(n: int, k: int) -> float:
    from math import comb

    return comb(n, k) * (0.5 ** n)


def build_paired_comparisons(detailed_df: pd.DataFrame) -> pd.DataFrame:
    """Compare each semi-supervised method with the shared baseline by seed."""
    records = []
    methods = ["SelfTraining", "LabelSpreading"]

    for proportion_pct, group in detailed_df.groupby("proportion_pct"):
        baseline = group[group["model"] == "Baseline_LogisticRegression"].set_index(
            "seed"
        )["macro_f1"]

        for method in methods:
            candidate = group[group["model"] == method].set_index("seed")["macro_f1"]
            paired = pd.concat(
                [candidate.rename("candidate"), baseline.rename("baseline")],
                axis=1,
                join="inner",
            ).dropna()
            differences = paired["candidate"] - paired["baseline"]
            n_pairs = len(differences)
            mean_difference = float(differences.mean())
            standard_error = float(differences.std(ddof=1) / sqrt(n_pairs))
            margin = T_CRITICAL_95_N5 * standard_error if n_pairs == 5 else 0.0

            records.append(
                {
                    "proportion_pct": proportion_pct,
                    "comparison": f"{method} vs Baseline",
                    "metric": "macro_f1",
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
