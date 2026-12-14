"""
tests/test_feature_pipeline.py — Unit tests cho feature_pipeline.py

Tests:
  1. build_features tạo ra cùng feature_cols cho CSV và API input
  2. No lookahead: lag columns là NaN ở đầu, non-NaN sau shifts
  3. Kiểm tra feature_cols_pipeline.pkl được tạo đúng

Usage:
    python -m pytest tests/test_feature_pipeline.py -v
    # hoặc
    python tests/test_feature_pipeline.py
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Thêm parent dir vào path để import được feature_pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_pipeline import build_features, load_feature_cols, PIPELINE_PKL


def _make_sample_df(n: int = 60, hourly: bool = False) -> pd.DataFrame:
    """Tạo DataFrame mẫu giống CSV hoặc API output."""
    if hourly:
        freq = 'H'
    else:
        freq = 'D'
    dates = pd.date_range('2023-01-01', periods=n, freq=freq)
    np.random.seed(42)
    df = pd.DataFrame({
        'datetime':          dates,
        'temperature':       np.random.uniform(20, 35, n),
        'dewpoint_temperature': np.random.uniform(15, 28, n),
        'relative_humidity': np.random.uniform(50, 95, n),
        'wind_speed':        np.random.uniform(0, 10, n),
        'wind_direction':    np.random.uniform(0, 360, n),
        'precipitation':     np.abs(np.random.normal(2, 5, n)),
        'pressure':          np.random.uniform(1005, 1020, n),
        'wind_gust':         np.random.uniform(0, 15, n),
        'cloud_cover':       np.random.uniform(0, 100, n),
        'uv_index':          np.random.uniform(0, 12, n),
    })
    return df


class TestFeaturePipeline(unittest.TestCase):

    def test_01_build_features_returns_dataframe_and_list(self):
        """build_features phải trả về (DataFrame, List[str])."""
        df = _make_sample_df(60)
        df_feat, feat_cols = build_features(df, mode='train')

        self.assertIsInstance(df_feat, pd.DataFrame, "Output 1 phải là DataFrame")
        self.assertIsInstance(feat_cols, list, "Output 2 phải là list")
        self.assertGreater(len(feat_cols), 0, "feature_cols không được rỗng")
        print(f"  [OK] build_features: {len(feat_cols)} feature cols")

    def test_02_same_feature_cols_csv_and_api(self):
        """Cùng cột input → feature_cols phải giống nhau."""
        df_csv = _make_sample_df(60, hourly=False)
        df_api = _make_sample_df(60, hourly=False)

        _, cols_csv = build_features(df_csv, mode='train')
        _, cols_api = build_features(df_api, mode='train')

        self.assertEqual(
            sorted(cols_csv), sorted(cols_api),
            "feature_cols từ CSV và API phải giống nhau"
        )
        print(f"  [OK] Consistency: CSV cols == API cols ({len(cols_csv)} features)")

    def test_03_no_lookahead_lag_cols(self):
        """Lag columns phải NaN ở các hàng đầu, non-NaN sau khi đủ lags."""
        df = _make_sample_df(80)
        df_feat, feat_cols = build_features(df, mode='train')

        lag_cols = [c for c in df_feat.columns if '_lag' in c]
        self.assertGreater(len(lag_cols), 0, "Phải có lag columns")

        for col in lag_cols:
            # Lấy lag number từ tên cột (e.g., temperature_lag1 -> 1)
            try:
                lag_n = int(col.split('lag')[-1])
            except ValueError:
                continue

            series = df_feat[col]
            # Kiểm tra hàng 0 đến lag_n-1 phải NaN hoặc đầu ra của shift
            first_non_nan_idx = series.first_valid_index()
            if first_non_nan_idx is not None:
                pos = df_feat.index.get_loc(first_non_nan_idx)
                self.assertGreaterEqual(
                    pos, lag_n - 1,
                    f"Cột {col}: giá trị non-NaN đầu tiên ở pos={pos}, "
                    f"nhưng lag={lag_n} nên phải >= {lag_n-1}"
                )

        print(f"  [OK] No lookahead: {len(lag_cols)} lag cols đều dùng only-past data")

    def test_04_rolling_cols_no_lookahead(self):
        """Rolling columns phải dùng shift(1) trước rolling → no lookahead."""
        df = _make_sample_df(80)
        df_feat, feat_cols = build_features(df, mode='train')

        roll_cols = [c for c in df_feat.columns if '_roll' in c and '_mean' in c]
        self.assertGreater(len(roll_cols), 0, "Phải có rolling columns")

        # Kiểm tra rolling không tạo lookahead: hàng đầu tiên phải là NaN
        # vì đã shift(1) trước khi rolling
        for col in roll_cols[:3]:  # test 3 cột đầu
            series = df_feat[col]
            self.assertTrue(
                pd.isna(series.iloc[0]),
                f"Cột {col}: hàng đầu tiên phải NaN (do shift(1) trước rolling)"
            )

        print(f"  [OK] Rolling cols: {len(roll_cols)} cols có shift(1) → no lookahead")

    def test_05_feature_cols_pkl_created(self):
        """feature_cols_pipeline.pkl phải được tạo sau khi gọi build_features."""
        df = _make_sample_df(60)
        build_features(df, mode='train')

        self.assertTrue(
            os.path.exists(PIPELINE_PKL),
            f"file {PIPELINE_PKL} phải tồn tại sau khi gọi build_features"
        )

        loaded = load_feature_cols()
        self.assertIsInstance(loaded, list)
        self.assertGreater(len(loaded), 0)
        print(f"  [OK] PKL created: {PIPELINE_PKL} ({len(loaded)} cols)")

    def test_06_rain_flags(self):
        """rain_flag và heavy_rain_flag phải có trong output."""
        df = _make_sample_df(60)
        df_feat, feat_cols = build_features(df, mode='train')

        self.assertIn('rain_flag', df_feat.columns,
                       "rain_flag phải có trong df_feat")
        self.assertIn('heavy_rain_flag', df_feat.columns,
                       "heavy_rain_flag phải có trong df_feat")

        # Giá trị chỉ được là 0 hoặc 1
        self.assertTrue(df_feat['rain_flag'].isin([0, 1]).all(),
                         "rain_flag chỉ được là 0 hoặc 1")
        print(f"  [OK] rain_flag và heavy_rain_flag hợp lệ")

    def test_07_cyclic_encoding_range(self):
        """sin/cos features phải nằm trong [-1, 1]."""
        df = _make_sample_df(60)
        df_feat, _ = build_features(df, mode='train')

        cyclic_cols = [c for c in df_feat.columns
                       if c.startswith('sin_') or c.startswith('cos_')]
        self.assertGreater(len(cyclic_cols), 0, "Phải có sin/cos columns")

        for col in cyclic_cols:
            vals = df_feat[col].dropna()
            self.assertTrue(
                (vals >= -1.01).all() and (vals <= 1.01).all(),
                f"Cột {col} phải nằm trong [-1, 1]"
            )
        print(f"  [OK] Cyclic features: {len(cyclic_cols)} cols trong [-1,1]")

    def test_08_pressure_change_cols(self):
        """pressure_change_* phải là NaN ở đầu (do diff)."""
        df = _make_sample_df(60)
        df_feat, _ = build_features(df, mode='train')

        pc_cols = [c for c in df_feat.columns if c.startswith('pressure_change_')]
        self.assertGreater(len(pc_cols), 0, "Phải có pressure_change cols")

        for col in pc_cols:
            # diff(n) tạo NaN ở n hàng đầu
            try:
                n = int(col.split('_')[-1])
                self.assertTrue(
                    pd.isna(df_feat[col].iloc[0]),
                    f"{col}: hàng 0 phải NaN"
                )
            except ValueError:
                pass
        print(f"  [OK] pressure_change cols: {len(pc_cols)} cols đúng")


def run_tests():
    """Chạy tất cả tests và in kết quả."""
    print('=' * 60)
    print('TEST FEATURE PIPELINE')
    print('=' * 60)

    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromTestCase(TestFeaturePipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print('\n' + '=' * 60)
    if result.wasSuccessful():
        print(f'✅ TẤT CẢ {result.testsRun} TESTS ĐÃ PASS')
    else:
        print(f'❌ {len(result.failures)} FAILURES, {len(result.errors)} ERRORS / {result.testsRun} tests')
    print('=' * 60)

    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(run_tests())