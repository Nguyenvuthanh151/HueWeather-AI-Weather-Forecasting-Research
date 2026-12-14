"""
Data_cleaner.py — Module làm sạch dữ liệu dùng chung (v4 - Extended)

Được import bởi:
  - data_merge_api.py       (làm sạch trước khi lưu CSV)
  - forecast_next_month.py  (làm sạch seed data trước inference — DỰ BÁO TỪ CSV)
  - predict_future_today.py (làm sạch live data — DỰ BÁO TƯƠNG LAI)
  - train_monthly.py        (làm sạch trước khi train và test)

⚠️  QUAN TRỌNG: forecast_next_month.py (CSV) và predict_future_today.py (tương lai)
    PHẢI ĐỌC DỮ LIỆU RIÊNG BIỆT để tránh lẫn lộn. Module này hỗ trợ cả 2 pipeline.

Biến input MỞ RỘNG (22 biến):
  10 biến gốc:
    temperature, dewpoint_temperature, relative_humidity,
    wind_speed, wind_direction, precipitation, cloud_cover, pressure,
    wind_gust, uv_index
  11 biến mới:
    shortwave_radiation, direct_radiation, diffuse_radiation,
    cloudcover_low, cloudcover_mid, cloudcover_high,
    visibility, soil_temperature_0cm, soil_moisture_0_1cm,
    wind_u_component_10m, wind_v_component_10m

Quy trình làm sạch theo thứ tự:
  1. Ép kiểu về số (coerce)
  2. Fix datetime → datetime64
  3. Tạo time features phong phú (basic + cyclical encoding)
  4. Tạo pressure_change nhiều mức (1d, 3d, 7d)
  5. Tạo lag features mở rộng
  6. Tạo rolling features mở rộng
  7. Tạo baseline climatology
  8. Tạo multi-horizon targets (t+1, t+3, t+7, t+14, t+30)
  9. Fill NaN: linear interpolate → ffill → bfill → median
  10. Clip vật lý: giới hạn theo thực tế khí tượng
  11. Cap outlier bằng IQR (chỉ cap, không xóa hàng)
  12. Feature selection (mutual info, tùy chọn)
"""

import numpy as np
import pandas as pd
import warnings
from typing import Optional, List, Tuple

warnings.filterwarnings('ignore')

# ─── BIẾN INPUT CHUẨN ─────────────────────────────────────────────────────────

# 10 biến gốc
BASE_INPUT_COLS = [
    'temperature',
    'dewpoint_temperature',
    'relative_humidity',
    'wind_speed',
    'wind_direction',
    'wind_gust',
    'cloud_cover',
    'pressure',
    'uv_index',
    'precipitation',
]

# 11 biến mới
NEW_INPUT_COLS = [
    'shortwave_radiation',
    'direct_radiation',
    'diffuse_radiation',
    'cloudcover_low',
    'cloudcover_mid',
    'cloudcover_high',
    'visibility',
    'soil_temperature_0cm',
    'soil_moisture_0_1cm',
    'wind_u_component_10m',
    'wind_v_component_10m',
]

# Tất cả 22 biến input
INPUT_COLS = BASE_INPUT_COLS + NEW_INPUT_COLS

# Cột cần giữ lại
KEEP_COLS = INPUT_COLS[:]

# Cột xóa bỏ — GIỮ LẠI precipitation_probability (model output thứ 3)
REMOVE_COLS = [
    'weather_icon',
    'weather_condition',
    'precipitation_accumulated',
]

# Multi-horizon
HORIZONS = [1, 3, 7, 14, 30]

# ─── GIỚI HẠN VẬT LÝ (physical bounds) ──────────────────────────────────────

PHYSICAL_BOUNDS = {
    # Biến gốc
    'temperature':              (5.0,    42.0),
    'dewpoint_temperature':     (0.0,    35.0),
    'relative_humidity':        (20.0,  100.0),
    'wind_speed':               (0.0,    25.0),
    'wind_direction':           (0.0,   360.0),
    'precipitation':            (0.0,   400.0),
    'precipitation_probability':(0.0,   100.0),   # ← thêm mới
    'cloud_cover':              (0.0,   100.0),
    'pressure':                 (970.0, 1040.0),
    'wind_gust':                (0.0,   130.0),
    'uv_index':                 (0.0,    12.0),
    # Biến mới
    'shortwave_radiation':      (0.0,   500.0),
    'direct_radiation':         (0.0,   500.0),
    'diffuse_radiation':        (0.0,   300.0),
    'cloudcover_low':           (0.0,   100.0),
    'cloudcover_mid':           (0.0,   100.0),
    'cloudcover_high':          (0.0,   100.0),
    'visibility':               (100.0, 15000.0),
    'soil_temperature_0cm':     (5.0,    50.0),
    'soil_moisture_0_1cm':      (0.01,   0.60),
    'wind_u_component_10m':     (-30.0,  30.0),
    'wind_v_component_10m':     (-30.0,  30.0),
}

# ─── THỨ TỰ CỘT CHUẨN ────────────────────────────────────────────────────────

STANDARD_COL_ORDER = [
    # Time index
    'datetime', 'year', 'month', 'day', 'dayofyear', 'week_of_year', 'season',
    'sin_month', 'cos_month', 'sin_doy', 'cos_doy',
    # 10 biến gốc + precipitation_probability (output model thứ 3)
    'temperature', 'dewpoint_temperature', 'relative_humidity', 'pressure',
    'wind_speed', 'wind_direction', 'wind_gust',
    'cloud_cover', 'uv_index', 'precipitation',
    'precipitation_probability',       # ← output model thứ 3
    # 11 biến mới
    'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
    'wind_u_component_10m', 'wind_v_component_10m',
    # Alerts
    'storm', 'heavy_rain', 'heatwave', 'lightning', 'flood_risk',
    # Pressure change nhiều mức
    'pressure_change_1d', 'pressure_change_3d', 'pressure_change_7d',
    # Lag features
    'temp_lag1', 'temp_lag2', 'temp_lag3', 'temp_lag7',
    'precip_lag1', 'precip_lag2', 'precip_lag3',
    'pressure_lag1', 'pressure_lag2', 'pressure_lag3',
    'humidity_lag1', 'wind_lag1', 'wind_lag2',
    # Rolling features
    'temp_roll3', 'temp_roll7', 'temp_roll14', 'temp_roll30',
    'precip_roll3', 'precip_roll7', 'precip_roll14', 'precip_roll30',
    'wind_roll3', 'wind_roll7',
    'pressure_roll3', 'pressure_roll7',
    # Baseline climatology
    'temp_baseline_clim', 'precip_baseline_clim',
    # Multi-horizon targets
    'temp_t1', 'temp_t3', 'temp_t7', 'temp_t14', 'temp_t30',
    'precip_t1', 'precip_t3', 'precip_t7', 'precip_t14', 'precip_t30',
]


# ─── DATETIME FIX ─────────────────────────────────────────────────────────────

def fix_datetime(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df.copy()
    if 'datetime' not in df.columns:
        if verbose:
            print("  [fix_datetime] ⚠️ Không tìm thấy cột 'datetime'")
        return df

    before_dtype = str(df['datetime'].dtype)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    after_dtype = str(df['datetime'].dtype)

    if verbose and before_dtype != after_dtype:
        print(f"  [fix_datetime] ✅ datetime: {before_dtype} → {after_dtype}")

    n_nat = df['datetime'].isna().sum()
    if n_nat > 0 and verbose:
        print(f"  [fix_datetime] ⚠️ {n_nat} hàng NaT sau parse — đã drop")
    df = df.dropna(subset=['datetime']).reset_index(drop=True)
    return df


# ─── TIME FEATURES ────────────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Tạo time features phong phú:
        year, month, day, dayofyear, week_of_year, season
        + cyclical encoding: sin/cos month, sin/cos dayofyear
    """
    df = df.copy()
    if 'datetime' not in df.columns:
        return df

    df = fix_datetime(df, verbose=False)

    df['year']         = df['datetime'].dt.year
    df['month']        = df['datetime'].dt.month
    df['day']          = df['datetime'].dt.day
    df['dayofyear']    = df['datetime'].dt.dayofyear
    df['week_of_year'] = df['datetime'].dt.isocalendar().week.astype(int)

    def _season(m):
        if m in (2, 3, 4):    return 1   # Xuân
        elif m in (5, 6, 7):  return 2   # Hè
        elif m in (8, 9, 10): return 3   # Thu
        else:                 return 4   # Đông

    df['season'] = df['month'].apply(_season)

    # Cyclical encoding
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12.0).round(6)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12.0).round(6)
    df['sin_doy']   = np.sin(2 * np.pi * df['dayofyear'] / 365.0).round(6)
    df['cos_doy']   = np.cos(2 * np.pi * df['dayofyear'] / 365.0).round(6)

    if verbose:
        print("  [add_time_features] ✅ year/month/day/doy/week/season + sin/cos cyclical")
    return df


# ─── PRESSURE CHANGE NHIỀU MỨC ────────────────────────────────────────────────

def add_pressure_change(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Pressure change nhiều mức:
      - pressure_change_1d: so với 1 ngày trước
      - pressure_change_3d: so với 3 ngày trước
      - pressure_change_7d: so với 7 ngày trước
    """
    df = df.copy()
    if 'pressure' not in df.columns:
        return df

    df['pressure_change_1d'] = df['pressure'].diff(1).round(3)
    df['pressure_change_3d'] = df['pressure'].diff(3).round(3)
    df['pressure_change_7d'] = df['pressure'].diff(7).round(3)

    if verbose:
        print("  [add_pressure_change] ✅ pressure_change: 1d, 3d, 7d")
    return df


# ─── LAG & ROLLING FEATURES ──────────────────────────────────────────────────

def add_lag_rolling_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Lag + Rolling đầy đủ:
    - temperature: lag 1/2/3/7, roll 3/7/14/30
    - precipitation: lag 1/2/3, roll 3/7/14/30
    - pressure: lag 1/2/3, roll 3/7
    - relative_humidity: lag 1
    - wind_speed: lag 1/2, roll 3/7
    """
    df = df.copy()

    if 'temperature' in df.columns:
        for lag in [1, 2, 3, 7]:
            df[f'temp_lag{lag}'] = df['temperature'].shift(lag)
        for win in [3, 7, 14, 30]:
            df[f'temp_roll{win}'] = df['temperature'].rolling(win, min_periods=1).mean()

    if 'precipitation' in df.columns:
        for lag in [1, 2, 3]:
            df[f'precip_lag{lag}'] = df['precipitation'].shift(lag)
        for win in [3, 7, 14, 30]:
            df[f'precip_roll{win}'] = df['precipitation'].rolling(win, min_periods=1).mean()

    if 'pressure' in df.columns:
        for lag in [1, 2, 3]:
            df[f'pressure_lag{lag}'] = df['pressure'].shift(lag)
        for win in [3, 7]:
            df[f'pressure_roll{win}'] = df['pressure'].rolling(win, min_periods=1).mean()

    if 'relative_humidity' in df.columns:
        df['humidity_lag1'] = df['relative_humidity'].shift(1)

    if 'wind_speed' in df.columns:
        df['wind_lag1'] = df['wind_speed'].shift(1)
        df['wind_lag2'] = df['wind_speed'].shift(2)
        for win in [3, 7]:
            df[f'wind_roll{win}'] = df['wind_speed'].rolling(win, min_periods=1).mean()

    if verbose:
        print("  [add_lag_rolling_features] ✅ lag: temp(1/2/3/7), precip(1/2/3), "
              "pressure(1/2/3), humidity(1), wind(1/2)")
        print("                              roll: temp(3/7/14/30), precip(3/7/14/30), "
              "pressure(3/7), wind(3/7)")
    return df


# ─── BASELINE CLIMATOLOGY ─────────────────────────────────────────────────────

def add_baseline_climatology(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Baseline: climatology mean theo (month, day).
    Đây là baseline đơn giản nhất để so sánh với model.
    """
    df = df.copy()
    if 'datetime' not in df.columns or 'temperature' not in df.columns:
        return df

    df['_md_key'] = df['datetime'].dt.strftime('%m-%d')

    df['temp_baseline_clim'] = df.groupby('_md_key')['temperature'].transform('mean').round(3)

    if 'precipitation' in df.columns:
        df['precip_baseline_clim'] = df.groupby('_md_key')['precipitation'].transform('mean').round(3)

    df = df.drop(columns=['_md_key'], errors='ignore')

    if verbose:
        print("  [add_baseline_climatology] ✅ Baseline climatology mean theo month+day")
    return df


# ─── MULTI-HORIZON TARGETS ────────────────────────────────────────────────────

def add_multi_horizon_targets(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Multi-horizon targets: t+1, t+3, t+7, t+14, t+30 cho temperature và precipitation.
    Dùng cho training multi-step model.
    """
    df = df.copy()

    if 'temperature' in df.columns:
        for h in HORIZONS:
            df[f'temp_t{h}'] = df['temperature'].shift(-h)

    if 'precipitation' in df.columns:
        for h in HORIZONS:
            df[f'precip_t{h}'] = df['precipitation'].shift(-h)

    if verbose:
        print(f"  [add_multi_horizon_targets] ✅ t+{HORIZONS} cho temperature, precipitation")
    return df


# ─── COLUMN FILTER ───────────────────────────────────────────────────────────

def filter_columns(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Xóa các cột không cần thiết."""
    df = df.copy()
    drop_cols = REMOVE_COLS + ['weather_code']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    if verbose:
        print(f"  [filter_columns] Đã xóa: {drop_cols}")
    return df


# ─── COLUMN REORDER ───────────────────────────────────────────────────────────

def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sắp xếp cột theo thứ tự chuẩn."""
    ordered = [c for c in STANDARD_COL_ORDER if c in df.columns]
    extra   = [c for c in df.columns if c not in STANDARD_COL_ORDER]
    return df[ordered + extra]


# ─── FILL NaN ─────────────────────────────────────────────────────────────────

def fill_nan(series: pd.Series) -> pd.Series:
    """Fill NaN theo thứ tự: interpolate → ffill → bfill → median."""
    s = series.copy()
    s = pd.to_numeric(s, errors='coerce')
    s = s.interpolate(method='linear', limit_direction='both')
    s = s.ffill()
    s = s.bfill()
    if s.isna().any():
        med = s.median()
        s = s.fillna(med if pd.notna(med) else 0.0)
    return s


# ─── CLIP VẬT LÝ ─────────────────────────────────────────────────────────────

def clip_physical(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Clip các giá trị vượt giới hạn vật lý."""
    df = df.copy()
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        n_lo = (df[col] < lo).sum()
        n_hi = (df[col] > hi).sum()
        if (n_lo + n_hi) > 0 and verbose:
            print(f"  [clip_physical] {col}: {n_lo}< {lo}, {n_hi}> {hi} → clip")
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df


# ─── CAP OUTLIER IQR ─────────────────────────────────────────────────────────

def cap_outliers_iqr(df: pd.DataFrame,
                     cols: Optional[list] = None,
                     k: float = 3.0,
                     verbose: bool = True) -> pd.DataFrame:
    """Cap outlier bằng IQR với hệ số k."""
    if cols is None:
        cols = [c for c in INPUT_COLS
                if c in df.columns
                and c not in ('wind_direction',)]

    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_out > 0 and verbose:
            print(f"  [cap_iqr] {col}: cap {n_out} outlier vào [{lo:.2f}, {hi:.2f}]")
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def cap_outliers_train_test(df_train: pd.DataFrame,
                            df_test: pd.DataFrame,
                            cols: Optional[list] = None,
                            k: float = 3.0,
                            verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tính IQR bound TRÊN TẬP TRAIN, áp dụng cho cả train và test.
    Returns: (df_train_capped, df_test_capped)
    """
    if cols is None:
        cols = [c for c in INPUT_COLS
                if c in df_train.columns
                and c not in ('wind_direction',)]

    df_train = df_train.copy()
    df_test  = df_test.copy()

    for col in cols:
        if col not in df_train.columns:
            continue
        q1 = df_train[col].quantile(0.25)
        q3 = df_train[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - k * iqr
        hi = q3 + k * iqr

        n_tr = ((df_train[col] < lo) | (df_train[col] > hi)).sum()
        n_te = ((df_test[col] < lo)  | (df_test[col] > hi)).sum() if len(df_test) > 0 else 0

        if (n_tr + n_te) > 0 and verbose:
            print(f"  [cap_train_test] {col}: train={n_tr}, test={n_te} "
                  f"→ clip vào [{lo:.2f}, {hi:.2f}]  (bound từ train)")

        df_train[col] = df_train[col].clip(lower=lo, upper=hi)
        if len(df_test) > 0:
            df_test[col] = df_test[col].clip(lower=lo, upper=hi)

    return df_train, df_test


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_metrics(y_true: pd.Series, y_pred: pd.Series, label: str = "") -> dict:
    """Tính MAE, RMSE, MAPE chuẩn."""
    y_true = pd.to_numeric(y_true, errors='coerce').dropna()
    y_pred = pd.to_numeric(y_pred, errors='coerce').dropna()
    idx = y_true.index.intersection(y_pred.index)
    yt, yp = y_true.loc[idx], y_pred.loc[idx]
    if len(yt) == 0:
        return {}
    mae  = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mask = yt != 0
    mape = float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100) if mask.sum() > 0 else np.nan
    result = {'MAE': round(mae, 3), 'RMSE': round(rmse, 3), 'MAPE%': round(mape, 2)}
    if label:
        print(f"  [Metrics] {label}: MAE={mae:.3f} | RMSE={rmse:.3f} | MAPE={mape:.2f}%")
    return result


# ─── FEATURE SELECTION ────────────────────────────────────────────────────────

def select_features_mutual_info(df: pd.DataFrame,
                                 target_col: str = 'temperature',
                                 keep_top: int = 40,
                                 exclude_cols: Optional[List[str]] = None,
                                 verbose: bool = True) -> Optional[List[str]]:
    """
    Feature selection dựa trên mutual information.
    Trả về list tên features được giữ lại.
    Trả về None nếu sklearn không có hoặc dữ liệu không đủ.
    """
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        if verbose:
            print("  [feature_selection] sklearn không có, bỏ qua")
        return None

    if exclude_cols is None:
        exclude_cols = []

    skip = {target_col, 'datetime'} | set(exclude_cols)
    skip.update({f'temp_t{h}' for h in HORIZONS})
    skip.update({f'precip_t{h}' for h in HORIZONS})
    skip.update({'temp_baseline_clim', 'precip_baseline_clim'})
    skip.update({c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])})

    feat_cols = [c for c in df.columns
                 if c not in skip and df[c].notna().sum() > 10]

    df_sel = df[feat_cols + [target_col]].dropna()
    if len(df_sel) < 50:
        if verbose:
            print("  [feature_selection] Quá ít dữ liệu, bỏ qua")
        return None

    X = df_sel[feat_cols].values
    y = df_sel[target_col].values

    mi = mutual_info_regression(X, y, random_state=42)
    mi_series = pd.Series(mi, index=feat_cols).sort_values(ascending=False)
    selected = mi_series.head(keep_top).index.tolist()

    if verbose:
        print(f"  [feature_selection] MI: giữ top {len(selected)}/{len(feat_cols)} features")
        print(f"  Top 10: {selected[:10]}")
    return selected


# ─── CLEAN DATAFRAME (FULL PIPELINE) ─────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame,
                    cols: Optional[list] = None,
                    apply_iqr_cap: bool = True,
                    k_iqr: float = 3.0,
                    add_features: bool = True,
                    verbose: bool = True) -> pd.DataFrame:
    """
    Hàm làm sạch tổng hợp — pipeline đầy đủ (22 biến + features mới):
      1. Fix datetime → datetime64
      2. Filter columns
      3. Time features (basic + cyclical)
      4. Pressure change nhiều mức
      5. Lag & rolling features mở rộng
      6. Baseline climatology
      7. Multi-horizon targets
      8. Fill NaN
      9. Clip physical
      10. Cap IQR
    """
    if cols is None:
        cols = [c for c in INPUT_COLS if c in df.columns]

    df = df.copy()

    if verbose:
        print(f"\n  [clean_dataframe] Làm sạch {len(df)} hàng, {len(cols)} biến...")

    # Bước 1: Fix datetime
    df = fix_datetime(df, verbose=verbose)

    # Bước 2: Filter columns
    df = filter_columns(df, verbose=verbose)

    # Bước 3-7: Feature engineering (tùy chọn)
    if add_features:
        df = add_time_features(df, verbose=verbose)
        df = add_pressure_change(df, verbose=verbose)
        df = add_lag_rolling_features(df, verbose=verbose)
        df = add_baseline_climatology(df, verbose=verbose)
        df = add_multi_horizon_targets(df, verbose=verbose)

    # Bước 8: Fill NaN
    nan_total_before = sum(df[c].isna().sum() for c in cols if c in df.columns)
    for col in cols:
        if col in df.columns and df[col].isna().any():
            df[col] = fill_nan(df[col])
    nan_total_after = sum(df[c].isna().sum() for c in cols if c in df.columns)
    if verbose and nan_total_before > 0:
        print(f"  [fill_nan] {nan_total_before} NaN → {nan_total_after} NaN còn lại")

    # Bước 9: Clip vật lý
    df = clip_physical(df, verbose=verbose)

    # Bước 10: Cap outlier IQR
    if apply_iqr_cap:
        df = cap_outliers_iqr(
            df,
            cols=[c for c in cols if c in df.columns and c not in ('wind_direction',)],
            k=k_iqr,
            verbose=verbose
        )

    # Sắp xếp cột chuẩn
    df = reorder_columns(df)

    # Kiểm tra cuối
    remaining_nan = {c: int(df[c].isna().sum())
                     for c in cols if c in df.columns and df[c].isna().any()}
    if remaining_nan and verbose:
        print(f"  [WARN] Còn NaN sau clean: {remaining_nan}")
    elif verbose:
        print(f"  [clean_dataframe] ✅ Hoàn tất — không còn NaN trong {len(cols)} biến")

    return df


# ─── CLEAN + SPLIT 70/15/15 ──────────────────────────────────────────────────

def clean_train_val_test_split(df: pd.DataFrame,
                               train_ratio: float = 0.70,
                               val_ratio: float = 0.15,
                               seq_len: int = 30,
                               verbose: bool = True):
    """
    Làm sạch + chia train/val/test theo tỉ lệ 70% / 15% / 15%.
    - Áp dụng đầy đủ feature engineering (22 biến + time/lag/roll/pressure_change...)
    - Cap outlier IQR: bound tính trên TRAIN, apply lên val+test

    Returns: (df_train, df_val, df_test)
    """
    cols = [c for c in INPUT_COLS if c in df.columns]
    df = df.copy()

    df = fix_datetime(df, verbose=verbose)
    df = df.sort_values('datetime').reset_index(drop=True)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  [clean_train_val_test_split] Bắt đầu làm sạch")
        print(f"  Tổng: {len(df)} hàng | train={train_ratio} | val={val_ratio} "
              f"| test={1-train_ratio-val_ratio:.2f}")
        print(f"{'='*60}")

    # Filter
    df = filter_columns(df, verbose=verbose)

    # Feature engineering
    df = add_time_features(df, verbose=verbose)
    df = add_pressure_change(df, verbose=verbose)
    df = add_lag_rolling_features(df, verbose=verbose)
    df = add_baseline_climatology(df, verbose=verbose)
    df = add_multi_horizon_targets(df, verbose=verbose)

    # Fill NaN (toàn bộ trước split)
    nan_before = sum(df[c].isna().sum() for c in cols if c in df.columns)
    for col in cols:
        if col in df.columns and df[col].isna().any():
            df[col] = fill_nan(df[col])
    nan_after = sum(df[c].isna().sum() for c in cols if c in df.columns)
    if verbose:
        print(f"\n  Fill NaN: {nan_before} → {nan_after}")

    # Clip vật lý
    if verbose:
        print(f"\n  Clip vật lý:")
    df = clip_physical(df, verbose=verbose)

    # Split 70 / 15 / 15
    n = len(df)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    n_train = min(n_train, n - 2 * seq_len - 2)
    n_val   = min(n_val,   n - n_train - seq_len - 1)

    df_train = df.iloc[:n_train].copy().reset_index(drop=True)
    df_val   = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
    df_test  = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

    if verbose:
        print(f"\n  Split 70/15/15:")
        print(f"    Train: {len(df_train):,} hàng "
              f"({df_train['datetime'].iloc[0].date()} → "
              f"{df_train['datetime'].iloc[-1].date()})")
        print(f"    Val  : {len(df_val):,} hàng "
              f"({df_val['datetime'].iloc[0].date()} → "
              f"{df_val['datetime'].iloc[-1].date()})")
        print(f"    Test : {len(df_test):,} hàng "
              f"({df_test['datetime'].iloc[0].date()} → "
              f"{df_test['datetime'].iloc[-1].date()})")

    # Cap outlier IQR — bound từ TRAIN
    if verbose:
        print(f"\n  Cap outlier IQR (k=3, bound từ tập train):")
    cap_cols = [c for c in cols
                if c in df_train.columns and c not in ('wind_direction',)]

    df_train, df_val  = cap_outliers_train_test(df_train, df_val,  cols=cap_cols, k=3.0, verbose=verbose)
    df_train, df_test = cap_outliers_train_test(df_train, df_test, cols=cap_cols, k=3.0, verbose=False)

    # Metrics baseline trên tập test
    if 'temp_baseline_clim' in df_test.columns and 'temperature' in df_test.columns:
        if verbose:
            compute_metrics(df_test['temperature'], df_test['temp_baseline_clim'],
                            "Baseline Climatology (test set)")

    # Sắp xếp cột
    df_train = reorder_columns(df_train)
    df_val   = reorder_columns(df_val)
    df_test  = reorder_columns(df_test)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  ✅ Làm sạch hoàn tất")
        print(f"  Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")
        print(f"  Biến : {len([c for c in INPUT_COLS if c in df_train.columns])}/22 có mặt")
        print(f"{'='*60}\n")

    return df_train, df_val, df_test


# ─── LEGACY: clean_train_test_split (tương thích ngược) ──────────────────────

def clean_train_test_split(df: pd.DataFrame,
                            train_ratio: float = 0.70,
                            seq_len: int = 30,
                            verbose: bool = True):
    """
    Tương thích ngược — gọi clean_train_val_test_split với val=0.15.
    Returns: (df_train, df_test)
    """
    df_train, df_val, df_test = clean_train_val_test_split(
        df, train_ratio=train_ratio, val_ratio=0.15, seq_len=seq_len, verbose=verbose
    )
    df_train_full = pd.concat([df_train, df_val], ignore_index=True)
    return df_train_full, df_test


# ─── SEED DATA FOR INFERENCE ──────────────────────────────────────────────────

def clean_seed_for_inference(df: pd.DataFrame,
                              feat_cols: list,
                              seq_len: int = 30,
                              verbose: bool = False) -> pd.DataFrame:
    """
    Làm sạch nhanh seed data trước khi chạy inference.
    Áp dụng cho CẢ 2 pipeline: CSV forecast và future forecast.
    """
    df = df.copy()

    if 'datetime' in df.columns:
        df = fix_datetime(df, verbose=verbose)

    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].isna().any():
            df[col] = fill_nan(df[col])

    for col in feat_cols:
        if col in PHYSICAL_BOUNDS and col in df.columns:
            lo, hi = PHYSICAL_BOUNDS[col]
            df[col] = df[col].clip(lower=lo, upper=hi)

    tail = df[feat_cols].tail(seq_len)
    still_nan = tail.isna().sum().sum()
    if still_nan > 0 and verbose:
        print(f"  [WARN] Seed tail({seq_len}) còn {still_nan} NaN → fill 0")
        df[feat_cols] = df[feat_cols].fillna(0.0)

    for col in feat_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df


# ─── VALIDATE ─────────────────────────────────────────────────────────────────

def validate_dataframe(df: pd.DataFrame,
                       cols: Optional[list] = None,
                       label: str = "") -> dict:
    """Kiểm tra và báo cáo chất lượng dữ liệu."""
    if cols is None:
        cols = [c for c in INPUT_COLS if c in df.columns]

    report = {}
    prefix = f"[{label}] " if label else ""
    issues = []

    for col in cols:
        if col not in df.columns:
            continue
        n_nan = int(df[col].isna().sum())
        if n_nan > 0:
            issues.append(f"{col}: {n_nan} NaN")
            report[col] = {'nan': n_nan}

    if issues:
        print(f"  {prefix}⚠️ Còn vấn đề: {', '.join(issues)}")
    else:
        print(f"  {prefix}✅ Dữ liệu sạch — {len(df)} hàng, {len(cols)} biến OK")

    return report


# ─── HELPER: ĐẶC ĐIỂM CSV FORECAST vs FUTURE FORECAST ────────────────────────

def prepare_csv_forecast_seed(df: pd.DataFrame,
                               feat_cols: list,
                               seq_len: int = 30,
                               verbose: bool = True) -> pd.DataFrame:
    """
    Chuẩn bị seed data cho DỰ BÁO TỪ CSV (forecast_next_month.py).
    Dùng dữ liệu cuối cùng trong file CSV (2015-2025).
    Phải gọi RIÊNG, KHÔNG dùng chung với future forecast.
    """
    if verbose:
        print(f"\n  [CSV Forecast Seed] Chuẩn bị seed từ CSV ({len(df)} hàng)")
        print(f"  Sẽ lấy tail({seq_len}) ngày cuối làm seed")

    df = clean_seed_for_inference(df, feat_cols, seq_len=seq_len, verbose=verbose)

    seed = df.tail(seq_len)[feat_cols].copy()
    if verbose:
        print(f"  [CSV Forecast Seed] ✅ Seed shape: {seed.shape}")
        if 'datetime' in df.columns:
            last_date = df['datetime'].iloc[-1]
            print(f"  [CSV Forecast Seed] Ngày cuối trong seed: {last_date}")
    return df


def prepare_future_forecast_seed(df_csv: pd.DataFrame,
                                  df_live: pd.DataFrame,
                                  feat_cols: list,
                                  seq_len: int = 30,
                                  verbose: bool = True) -> pd.DataFrame:
    """
    Chuẩn bị seed data cho DỰ BÁO TƯƠNG LAI (predict_future_today.py).
    Kết hợp CSV 2015-2025 + live API data đến ngày hiện tại.
    Phải gọi RIÊNG, KHÔNG dùng chung với CSV forecast.
    """
    if verbose:
        print(f"\n  [Future Forecast Seed] Kết hợp CSV ({len(df_csv)} hàng) + Live ({len(df_live)} hàng)")

    # Đảm bảo cả 2 có datetime
    df_csv  = fix_datetime(df_csv,  verbose=False)
    df_live = fix_datetime(df_live, verbose=False)

    # Lấy ngày cuối của CSV
    csv_end = df_csv['datetime'].max() if 'datetime' in df_csv.columns else None

    if csv_end is not None and 'datetime' in df_live.columns:
        # Chỉ lấy live data SAU thời gian cuối CSV
        df_live_new = df_live[df_live['datetime'] > csv_end].copy()
        if verbose:
            print(f"  CSV end: {csv_end.date()} | Live rows sau CSV: {len(df_live_new)}")
    else:
        df_live_new = df_live.copy()

    # Kết hợp
    if len(df_live_new) > 0:
        df_combined = pd.concat([df_csv, df_live_new], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset='datetime').sort_values('datetime').reset_index(drop=True)
    else:
        df_combined = df_csv.copy()

    if verbose:
        print(f"  Combined: {len(df_combined)} hàng")

    # Thêm đầy đủ features cho combined data
    df_combined = add_time_features(df_combined, verbose=verbose)
    df_combined = add_pressure_change(df_combined, verbose=verbose)
    df_combined = add_lag_rolling_features(df_combined, verbose=verbose)
    df_combined = add_baseline_climatology(df_combined, verbose=verbose)

    df_combined = clean_seed_for_inference(df_combined, feat_cols, seq_len=seq_len, verbose=verbose)

    if verbose:
        print(f"  [Future Forecast Seed] ✅ Seed shape: {df_combined.tail(seq_len)[feat_cols].shape}")
        if 'datetime' in df_combined.columns:
            last_date = df_combined['datetime'].iloc[-1]
            print(f"  [Future Forecast Seed] Ngày cuối trong seed: {last_date}")

    return df_combined