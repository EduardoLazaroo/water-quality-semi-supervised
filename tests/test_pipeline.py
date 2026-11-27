import os
import unittest

import numpy as np

from src.data_loader import load_and_validate_data
from src.preprocessing import (
    create_semi_supervised_scenario,
    fit_and_transform_pipeline,
    split_train_test,
)


class PipelineIntegrityTests(unittest.TestCase):
    def test_preprocessing_does_not_leak_test_statistics(self):
        X_train = np.array(
            [
                [1.0, np.nan],
                [2.0, 10.0],
                [3.0, 20.0],
                [4.0, 30.0],
            ]
        )
        X_test_clean = np.array([[2.0, np.nan], [3.0, 15.0]])
        X_test_shifted = np.array([[2.0, np.nan], [10000.0, 99999.0]])

        tr_a, _, imp_a, sc_a = fit_and_transform_pipeline(X_train, X_test_clean)
        tr_b, _, imp_b, sc_b = fit_and_transform_pipeline(X_train, X_test_shifted)

        np.testing.assert_allclose(tr_a, tr_b)
        np.testing.assert_allclose(imp_a.statistics_, imp_b.statistics_)
        np.testing.assert_allclose(sc_a.mean_, sc_b.mean_)
        np.testing.assert_allclose(sc_a.scale_, sc_b.scale_)

    def test_semi_supervised_partition_is_stratified_and_deterministic(self):
        y = np.array([0] * 60 + [1] * 40)

        y_semi_1, mask_1 = create_semi_supervised_scenario(y, 0.10, random_state=42)
        y_semi_2, mask_2 = create_semi_supervised_scenario(y, 0.10, random_state=42)

        np.testing.assert_array_equal(y_semi_1, y_semi_2)
        np.testing.assert_array_equal(mask_1, mask_2)
        self.assertEqual(int((y_semi_1 == 0).sum()), 6)
        self.assertEqual(int((y_semi_1 == 1).sum()), 4)
        self.assertEqual(int((y_semi_1 == -1).sum()), 90)

    def test_dataset_schema_and_split_sizes(self):
        data_path = os.path.join("data", "water_potability.csv")
        df = load_and_validate_data(data_path)
        X_tr, X_te, y_tr, y_te, features = split_train_test(df, test_size=0.2, random_state=42)

        self.assertEqual(len(features), 9)
        self.assertEqual(len(X_tr) + len(X_te), len(df))
        self.assertEqual(len(y_tr), 2620)
        self.assertEqual(len(y_te), 656)


if __name__ == "__main__":
    unittest.main()
