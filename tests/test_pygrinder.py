"""
PyGrinder test cases.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest

import numpy as np
import torch

from pygrinder import (
    block_missing,
    calc_missing_rate,
    fill_and_get_mask,
    mar_logistic,
    masked_fill,
    mcar,
    mcar_little_test,
    mnar_nonuniform,
    mnar_t,
    mnar_x,
    rdo,
    seq_missing,
)

DEFAULT_MISSING_RATE = 0.1
NaN = 1


class TestPyGrinder(unittest.TestCase):
    def test_0_mcar(self):
        X = np.random.randn(128, 10, 36)
        X_with_missing = mcar(
            X,
            p=DEFAULT_MISSING_RATE,
        )
        X_with_missing, missing_mask = fill_and_get_mask(X_with_missing, NaN)

        assert np.sum(X_with_missing[(1 - missing_mask).astype(bool)]) == NaN * np.sum(1 - missing_mask)
        # as list
        list_X_with_missing = masked_fill(
            X_with_missing.tolist(),
            (1 - missing_mask).tolist(),
            np.nan,
        ).tolist()
        _ = calc_missing_rate(list_X_with_missing)
        # as torch tensor
        tensor_X_with_missing = masked_fill(
            torch.from_numpy(X_with_missing),
            torch.from_numpy(1 - missing_mask),
            torch.nan,
        )
        _ = calc_missing_rate(tensor_X_with_missing)
        # as numpy array
        X_with_missing = masked_fill(X_with_missing, 1 - missing_mask, np.nan)
        actual_missing_rate = calc_missing_rate(X_with_missing)
        assert round(actual_missing_rate, 1) == DEFAULT_MISSING_RATE, (
            f"Actual missing rate is {actual_missing_rate}, not given {DEFAULT_MISSING_RATE}"
        )
        test_pvalue = mcar_little_test(X_with_missing.reshape(128, -1))
        print(f"MCAR Little test p_value for MCAR_return_masks: {test_pvalue}")

        # only add missing values into X
        X = torch.randn(128, 10, 36)
        X_with_nan = mcar(X, p=DEFAULT_MISSING_RATE)
        test_pvalue = mcar_little_test(X_with_nan.numpy().reshape(128, -1))
        print(f"MCAR Little test p_value for MCAR_not_return_masks: {test_pvalue}")

    def test_1_mar(self):
        X = np.random.randn(128, 36)
        X_with_missing = mar_logistic(X, obs_rate=0.1, missing_rate=0.2)
        X_with_missing, missing_mask = fill_and_get_mask(X_with_missing, NaN)
        X_with_missing = masked_fill(X_with_missing, 1 - missing_mask, np.nan)
        actual_missing_rate = calc_missing_rate(X_with_missing)
        assert round(actual_missing_rate, 1) > 0, f"Actual missing rate is {actual_missing_rate}"
        test_pvalue = mcar_little_test(X_with_missing.reshape(128, -1))
        print(f"MCAR Little test p_value for MAR_return_masks: {test_pvalue}")

        # only add missing values into X
        X = torch.randn(128, 36)
        X_with_nan = mar_logistic(X, obs_rate=0.1, missing_rate=0.2)
        test_pvalue = mcar_little_test(X_with_nan.numpy().reshape(128, -1))
        print(f"MCAR Little test p_value for MAR_not_return_masks: {test_pvalue}")

    def test_2_mnar(self):
        X = np.random.randn(128, 10, 36)

        # mnar_x
        X_with_missing = mnar_x(X, offset=0)
        X_with_missing, missing_mask = fill_and_get_mask(X_with_missing, NaN)
        X_with_missing = masked_fill(X_with_missing, 1 - missing_mask, np.nan)
        actual_missing_rate = calc_missing_rate(X_with_missing)
        assert round(actual_missing_rate, 1) > 0, f"Actual missing rate is {actual_missing_rate}"
        test_pvalue = mcar_little_test(X_with_missing.reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_X_return_masks: {test_pvalue}")

        # mnar_t
        X_with_missing = mnar_t(X, cycle=20, pos=10, scale=3)
        X_with_missing, missing_mask = fill_and_get_mask(X_with_missing, NaN)
        X_with_missing = masked_fill(X_with_missing, 1 - missing_mask, np.nan)
        actual_missing_rate = calc_missing_rate(X_with_missing)
        assert round(actual_missing_rate, 1) > 0, f"Actual missing rate is {actual_missing_rate}"
        test_pvalue = mcar_little_test(X_with_missing.reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_T_return_masks: {test_pvalue}")

        # mnar_nonuniform
        X_with_missing, _ = mnar_nonuniform(X, p=0.5, increase_factor=0.5)
        X_with_missing, missing_mask = fill_and_get_mask(X_with_missing, NaN)
        X_with_missing = masked_fill(X_with_missing, 1 - missing_mask, np.nan)
        actual_missing_rate = calc_missing_rate(X_with_missing)
        assert round(actual_missing_rate, 1) > 0, f"Actual missing rate is {actual_missing_rate}"
        test_pvalue = mcar_little_test(X_with_missing.reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_Non_Uniform_Masking_return_masks: {test_pvalue}")

        # only add missing values into X
        # mnar_x
        X = torch.randn(128, 10, 36)
        X_with_nan = mnar_x(X, offset=0)
        test_pvalue = mcar_little_test(X_with_nan.numpy().reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_X_not_return_masks: {test_pvalue}")

        # mnar_t
        X_with_nan = mnar_t(X, cycle=20, pos=10, scale=3)
        test_pvalue = mcar_little_test(X_with_nan.numpy().reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_T_not_return_masks: {test_pvalue}")

        # mnar_nonuniform
        X_with_nan, _ = mnar_nonuniform(X, p=0.5, increase_factor=0.5)
        test_pvalue = mcar_little_test(X_with_nan.numpy().reshape(128, -1))
        print(f"MCAR Little test p_value for MNAR_Non_Uniform_Masking_not_return_masks: {test_pvalue}")

    def test_3_rdo(self):
        X = np.random.randn(128, 10, 36)
        X_with_missing = mcar(
            X,
            p=DEFAULT_MISSING_RATE,
        )
        n_observations = (~np.isnan(X_with_missing)).sum()
        n_rdo = round(DEFAULT_MISSING_RATE * n_observations)

        X_with_rdo = rdo(X_with_missing, p=DEFAULT_MISSING_RATE)
        n_left_observations = (~np.isnan(X_with_rdo)).sum()
        assert n_left_observations == n_observations - n_rdo

        X_with_missing = torch.from_numpy(X_with_missing)
        X_with_rdo = rdo(X_with_missing, p=DEFAULT_MISSING_RATE)
        n_left_observations = (~torch.isnan(X_with_rdo)).sum()
        assert n_left_observations == n_observations - n_rdo

    def test_missing_start_indices_out_of_bounds(self):
        # An invalid start can otherwise point into a neighboring feature or
        # sample once the input is flattened.
        data = np.zeros((2, 4, 3))
        cases = [
            (seq_missing, {"p": 0.5, "seq_len": 2}, 3),
            (block_missing, {"factor": 1 / 3, "block_len": 2, "block_width": 2}, 2),
        ]
        for x in (data, torch.from_numpy(data.copy())):
            for mask, kwargs, first_invalid_feature in cases:
                for features in ([], [-1], [first_invalid_feature], [0, first_invalid_feature]):
                    with self.subTest(backend=type(x), mask=mask.__name__, features=features):
                        with self.assertRaisesRegex(ValueError, "feature_idx"):
                            mask(x, **kwargs, feature_idx=features)
                for steps in ([], [-1], [0, 3]):
                    with self.subTest(backend=type(x), mask=mask.__name__, steps=steps):
                        with self.assertRaisesRegex(ValueError, "step_idx"):
                            mask(x, **kwargs, step_idx=steps)

    def test_missing_last_valid_start(self):
        # A single possible start and a hit rate of 1 make the mask deterministic.
        data = np.zeros((2, 4, 3))
        data[0, 0, 0] = np.nan
        for x in (data.copy(), torch.from_numpy(data.copy())):
            seq = seq_missing(x, p=0.5, seq_len=2, feature_idx=[2], step_idx=[2])
            expected = data.copy()
            expected[:, 2:, 2] = np.nan
            np.testing.assert_array_equal(np.asarray(seq), expected)

            block = block_missing(x, factor=1 / 3, block_len=2, block_width=2, feature_idx=[1], step_idx=[2])
            expected[:, 2:, 1:] = np.nan
            np.testing.assert_array_equal(np.asarray(block), expected)
            np.testing.assert_array_equal(np.asarray(x), data)

    def test_4_seq_missing(self):
        n_samples, n_steps, n_features = 128, 24, 10
        X = np.random.randn(n_samples, n_steps, n_features)

        p, seq_len = 0.1, 3
        X_with_seq_missing = seq_missing(X, p, seq_len)
        actual_missing_rate = calc_missing_rate(X_with_seq_missing)
        print(f"sequence {p} actual_missing_rate: {actual_missing_rate}")
        # assert round(actual_missing_rate, 1) == p

        p, seq_len = 0.5, 3
        X_with_seq_missing = seq_missing(X, p, seq_len)
        actual_missing_rate = calc_missing_rate(X_with_seq_missing)
        print(f"sequence {p} actual_missing_rate: {actual_missing_rate}")
        # assert round(actual_missing_rate, 1) == p

        X = torch.from_numpy(X)
        p, seq_len = 0.9, 3
        X_with_seq_missing = seq_missing(X, p, seq_len)
        actual_missing_rate = calc_missing_rate(X_with_seq_missing)
        print(f"sequence {p} actual_missing_rate: {actual_missing_rate}")
        # assert round(actual_missing_rate, 1) == p

    def test_4_block_missing(self):
        n_samples, n_steps, n_features = 128, 24, 10
        X = np.random.randn(n_samples, n_steps, n_features)

        factor, block_len, block_width = 0.1, 5, 5
        X_with_block_missing = block_missing(X, factor, block_len, block_width)
        actual_missing_rate = calc_missing_rate(X_with_block_missing)
        print(f"block {factor} actual_missing_rate: {actual_missing_rate}")

        factor, block_len, block_width = 0.5, 5, 5
        X_with_block_missing = block_missing(X, factor, block_len, block_width)
        actual_missing_rate = calc_missing_rate(X_with_block_missing)
        print(f"block {factor} actual_missing_rate: {actual_missing_rate}")

        X = torch.from_numpy(X)
        factor, block_len, block_width = 0.9, 5, 5
        X_with_block_missing = block_missing(X, factor, block_len, block_width)
        actual_missing_rate = calc_missing_rate(X_with_block_missing)
        print(f"block {factor} actual_missing_rate: {actual_missing_rate}")


if __name__ == "__main__":
    unittest.main()
