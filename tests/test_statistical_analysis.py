import unittest

import pandas as pd

from src.statistical_analysis import build_paired_comparisons


class PairedComparisonTests(unittest.TestCase):
    def test_builds_paired_results_for_each_method(self):
        rows = []
        for seed in range(5):
            rows.extend(
                [
                    {
                        "proportion_pct": 20,
                        "seed": seed,
                        "model": "Baseline_LogisticRegression",
                        "macro_f1": 0.40,
                    },
                    {
                        "proportion_pct": 20,
                        "seed": seed,
                        "model": "SelfTraining",
                        "macro_f1": 0.42,
                    },
                    {
                        "proportion_pct": 20,
                        "seed": seed,
                        "model": "LabelSpreading",
                        "macro_f1": 0.50,
                    },
                ]
            )

        result = build_paired_comparisons(pd.DataFrame(rows))

        self.assertEqual(len(result), 2)
        label_spreading = result[
            result["comparison"] == "LabelSpreading vs Baseline"
        ].iloc[0]
        self.assertEqual(label_spreading["n_paired_runs"], 5)
        self.assertAlmostEqual(label_spreading["mean_difference"], 0.10)
        self.assertEqual(label_spreading["candidate_wins"], 5)
        self.assertAlmostEqual(label_spreading["sign_test_pvalue"], 0.0625)


if __name__ == "__main__":
    unittest.main()
