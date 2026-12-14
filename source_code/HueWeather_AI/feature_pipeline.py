"""
feature_pipeline.py — Chuẩn hóa feature engineering dùng chung toàn dự án (v1)

Hàm chính:
    build_features(df, mode) -> (df_features, feature_cols)

mode: 'train' | 'inference'
  - 'train'     : dùng khi train/evaluate (có thể dùng toàn bộ dữ liệu)
  - 'inference' : dùng khi predict (chỉ past data, không lookahead)

Tất cả transforms đều only-past data (shift/rolling không center).
Lưu feature_cols vào model/feature_cols_pipeline.pkl.
"""

import os
import math
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
from typing import List, Tuple

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

_BD = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_BD, 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

PIPELINE_PKL = os.path.join(MODEL_DIR, 'feature_cols_pipeline.pkl')

# Biến có lag features
LAG_VARS = [
    'temperature', 'pressure', 'relative_humidity',
    'precipitation', 'wind_speed', 'wind_gust', 'dewpoint_temperature',
]

# Lags: nếu data daily dùng [1,3,7,14,30]; nếu data hourly dùng [1,3,6,12,24]
DAILY_LAGS   = [1, 3, 7, 14, 30]
HOURLY_LAGS  = [1, 3, 6, 12, 24]

# Rolling windows
ROLL_WINDOWS = [3, 6, 12, 24]  # dùng chung (daily: 3/6/12/24 ngày)

# Pressure change windows
PRESSURE_CHANGE_WINDOWS = [3, 6, 24]


def _detect_freq(df: pd.DataFrame) -> str:
    """Phát hiện tần suất data: 'daily' hoặc 'hourly'."""
    if not isinstance(df.index, pd.DatetimeIndex):
        return 'daily'
    diffs = df.index.to_series().diff().dropna()
    if len(diffs) == 0:
        return 'daily'
    median_diff = diffs.median()
    if median_diff <= pd.Timedelta(hours=2):
        return 'hourly'
    return 'daily'


def _normalize_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa UTC → UTC+7, set DatetimeIndex."""
    df = df.copy()
    if 'datetime' in df.columns:
        dt = pd.to_datetime(df['datetime'], errors='coerce', utc=False)
        # Nếu chưa có timezone info, giả sử là UTC+7 (local)
        if dt.dt.tz is None:
            dt = dt.dt.tz_localize('Asia/Bangkok', ambiguous='infer',
                                   nonexistent='shift_forward')
        else:
            dt = dt.dt.tz_convert('Asia/Bangkok')
        df.index = dt
        df = df.drop(columns=['datetime'], errors='ignore')
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame phải có cột 'datetime' hoặc DatetimeIndex.")
    df = df.sort_index()
    df.index = df.index.tz_localize(None)  # bỏ tz để tính toán dễ hơn
    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time features cơ bản + sin/cos cyclic encoding."""
    df = df.copy()
    idx = df.index
    df['hour']       = idx.hour
    df['dayofweek']  = idx.dayofweek
    df['month']      = idx.month
    df['day']        = idx.day
    df['dayofyear']  = idx.dayofyear
    df['week_of_year'] = idx.isocalendar().week.astype(int)
    df['year']       = idx.year

    def _season(m):
        if m in (2, 3, 4):    return 1
        elif m in (5, 6, 7):  return 2
        elif m in (8, 9, 10): return 3
        else:                 return 4
    df['season'] = df['month'].apply(_season)

    # Cyclic encoding
    df['sin_hour']   = np.sin(2 * np.pi * df['hour']       / 24.0)
    df['cos_hour']   = np.cos(2 * np.pi * df['hour']       / 24.0)
    df['sin_dow']    = np.sin(2 * np.pi * df['dayofweek']  / 7.0)
    df['cos_dow']    = np.cos(2 * np.pi * df['dayofweek']  / 7.0)
    df['sin_month']  = np.sin(2 * np.pi * df['month']      / 12.0)
    df['cos_month']  = np.cos(2 * np.pi * df['month']      / 12.0)
    df['sin_doy']    = np.sin(2 * np.pi * df['dayofyear']  / 365.0)
    df['cos_doy']    = np.cos(2 * np.pi * df['dayofyear']  / 365.0)
    return df


def _add_lag_features(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Lag features cho LAG_VARS với lags phù hợp theo tần suất."""
    df = df.copy()
    lags = HOURLY_LAGS if freq == 'hourly' else DAILY_LAGS
    for var in LAG_VARS:
        if var not in df.columns:
            continue
        for lag in lags:
            col_name = f'{var}_lag{lag}'
            df[col_name] = df[var].shift(lag)  # shift > 0 = only past
    return df


def _add_rolling_features(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Rolling mean/std/sum cho LAG_VARS với windows ROLL_WINDOWS."""
    df = df.copy()
    for var in LAG_VARS:
        if var not in df.columns:
            continue
        for win in ROLL_WINDOWS:
            # min_periods=1 để không tạo quá nhiều NaN ở đầu
            # center=False đảm bảo chỉ dùng past
            df[f'{var}_roll{win}_mean'] = (
                df[var].shift(1).rolling(win, min_periods=1, center=False).mean()
            )
            df[f'{var}_roll{win}_std'] = (
                df[var].shift(1).rolling(win, min_periods=1, center=False).std()
            )
            if var == 'precipitation':
                df[f'{var}_roll{win}_sum'] = (
                    df[var].shift(1).rolling(win, min_periods=1, center=False).sum()
                )
    return df


def _add_pressure_change(df: pd.DataFrame) -> pd.DataFrame:
    """Pressure change nhiều mức (chỉ past)."""
    if 'pressure' not in df.columns:
        return df
    df = df.copy()
    for win in PRESSURE_CHANGE_WINDOWS:
        df[f'pressure_change_{win}'] = df['pressure'].diff(win)
    return df


def _add_rain_acc(df: pd.DataFrame) -> pd.DataFrame:
    """Rain accumulation aggregates (rolling sum past)."""
    if 'precipitation' not in df.columns:
        return df
    df = df.copy()
    for win in [3, 7, 14, 30]:
        df[f'rain_acc_{win}d'] = (
            df['precipitation'].shift(1)
            .rolling(win, min_periods=1, center=False).sum()
        )
    return df


def _add_wind_components(df: pd.DataFrame) -> pd.DataFrame:
    """Tính wind_u / wind_v từ speed + direction nếu chưa có."""
    df = df.copy()
    if 'wind_speed' in df.columns and 'wind_direction' in df.columns:
        ws  = pd.to_numeric(df['wind_speed'],     errors='coerce').fillna(0)
        wd  = pd.to_numeric(df['wind_direction'], errors='coerce').fillna(0)
        wd_rad = wd * math.pi / 180.0
        if 'wind_u_component_10m' not in df.columns or df['wind_u_component_10m'].isna().all():
            df['wind_u'] = (-ws * np.sin(wd_rad)).round(4)
        if 'wind_v_component_10m' not in df.columns or df['wind_v_component_10m'].isna().all():
            df['wind_v'] = (-ws * np.cos(wd_rad)).round(4)
    return df


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Interaction features: heat_index, temp_change."""
    df = df.copy()

    # Heat Index (Steadman approximation)
    if 'temperature' in df.columns and 'relative_humidity' in df.columns:
        T  = pd.to_numeric(df['temperature'],       errors='coerce')
        RH = pd.to_numeric(df['relative_humidity'], errors='coerce')
        # Chuyển sang Fahrenheit để dùng công thức chuẩn rồi đổi lại
        T_f = T * 9/5 + 32
        HI_f = (-42.379 + 2.04901523*T_f + 10.14333127*RH
                - 0.22475541*T_f*RH - 0.00683783*T_f**2
                - 0.05481717*RH**2 + 0.00122874*T_f**2*RH
                + 0.00085282*T_f*RH**2 - 0.00000199*T_f**2*RH**2)
        df['heat_index'] = ((HI_f - 32) * 5/9).round(2)

    # Temperature change (past only: shift(1))
    if 'temperature' in df.columns:
        df['temp_change_1d'] = df['temperature'].diff(1)
        df['temp_change_3d'] = df['temperature'].diff(3)

    return df


def _add_rain_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo rain_flag và heavy_rain_flag."""
    df = df.copy()
    if 'precipitation' in df.columns:
        prec = pd.to_numeric(df['precipitation'], errors='coerce').fillna(0)
        df['rain_flag']       = (prec > 0.1).astype(int)
        df['heavy_rain_flag'] = (prec > 50.0).astype(int)
    return df


def _get_feature_cols(df: pd.DataFrame, raw_cols: list) -> List[str]:
    """Lấy danh sách feature columns (loại trừ raw input cols và datetime)."""
    exclude = set(raw_cols) | {'datetime'}
    feature_cols = [
        c for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return sorted(feature_cols)


def build_features(
    df: pd.DataFrame,
    mode: str = 'train',
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Pipeline feature engineering chuẩn cho toàn dự án.

    Parameters
    ----------
    df   : DataFrame với cột 'datetime' (hoặc DatetimeIndex) và các biến thời tiết.
    mode : 'train' hoặc 'inference'

    Returns
    -------
    df_features  : DataFrame đã có datetime làm index và tất cả features
    feature_cols : List[str] — thứ tự feature columns (được lưu vào pkl)
    """
    if df is None or len(df) == 0:
        raise ValueError("build_features: df rỗng.")

    # Lưu cột gốc để loại trừ khỏi feature_cols
    raw_cols = [c for c in df.columns if c != 'datetime']

    # 1. Normalize datetime, set index
    try:
        df_feat = _normalize_datetime(df)
    except Exception as e:
        logger.warning(f"[feature_pipeline] _normalize_datetime failed: {e}. Dùng index gốc.")
        df_feat = df.copy()
        if 'datetime' in df_feat.columns:
            df_feat.index = pd.to_datetime(df_feat['datetime'], errors='coerce')
            df_feat = df_feat.drop(columns=['datetime'], errors='ignore')

    # Phát hiện tần suất
    freq = _detect_freq(df_feat)

    # 2. Time features
    df_feat = _add_time_features(df_feat)

    # 3. Rain flags
    df_feat = _add_rain_flags(df_feat)

    # 4. Wind components
    df_feat = _add_wind_components(df_feat)

    # 5. Pressure change
    df_feat = _add_pressure_change(df_feat)

    # 6. Rain accumulation
    df_feat = _add_rain_acc(df_feat)

    # 7. Lag features
    df_feat = _add_lag_features(df_feat, freq)

    # 8. Rolling features
    df_feat = _add_rolling_features(df_feat, freq)

    # 9. Interaction features
    df_feat = _add_interaction_features(df_feat)

    # 10. Lấy feature_cols (loại trừ raw)
    feature_cols = _get_feature_cols(df_feat, raw_cols)

    # 11. Lưu feature_cols_pipeline.pkl
    try:
        joblib.dump(feature_cols, PIPELINE_PKL)
        logger.info(f"[feature_pipeline] Đã lưu feature_cols ({len(feature_cols)} cols): {PIPELINE_PKL}")
    except Exception as e:
        logger.warning(f"[feature_pipeline] Không lưu được pkl: {e}")

    return df_feat, feature_cols


def load_feature_cols() -> List[str]:
    """Load feature_cols từ pkl. Trả [] nếu không tìm thấy."""
    if os.path.exists(PIPELINE_PKL):
        return joblib.load(PIPELINE_PKL)
    logger.warning(f"[feature_pipeline] Không tìm thấy {PIPELINE_PKL}. Trả list rỗng.")
    return []