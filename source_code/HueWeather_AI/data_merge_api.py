"""
data_merge_api.py — Tạo file CSV đầy đủ cho model (v4 - Extended)

Input  : data/oiko_hue_2015_to_2025.csv  (hourly, 5 biến gốc)
Output : data/oiko_hue_2015_2025.csv     (daily, 22 biến + features)

Quy trình:
  1. Đọc file hourly gốc → resample → daily mean
  2. Đổi tên cột gốc sang tên chuẩn
  3. Lấy THÊM 11 biến mới từ Open-Meteo Archive API:
       shortwave_radiation, direct_radiation, diffuse_radiation,
       cloudcover_low, cloudcover_mid, cloudcover_high,
       visibility, soil_temperature_0cm, soil_moisture_0_1cm,
       wind_u_component_10m, wind_v_component_10m
     + 5 biến gốc API: wind_gust, cloud_cover, pressure, uv_index, precipitation
  4. Tạo features:
     - Time features: year, month, day, dayofyear, season, week_of_year,
                      sin/cos month, sin/cos dayofyear
     - Lag features: temp_lag1/2/3/7, precip_lag1/2/3, wind_lag1/2,
                     pressure_lag1/2/3, humidity_lag1
     - Rolling features: temp_roll3/7/14/30, precip_roll3/7/14/30,
                         wind_roll3/7, pressure_roll3/7
     - pressure_change nhiều mức: 1h, 3h, 6h, 12h, 24h proxy qua daily
     - multi-horizon targets: t+1, t+3, t+7, t+14, t+30
     - baseline: climatology mean theo month+day
  5. Feature selection: mutual_info (giữ top N features)
  6. Xử lý outlier: IQR clip với bound từ train
  7. Metrics chuẩn: MAE, RMSE, MAPE được log khi validate

Usage:
    python data_merge_api.py              # Tạo file đầy đủ
    python data_merge_api.py --year 2024  # Test nhanh một năm
    python data_merge_api.py --no-save    # Chỉ kiểm tra, không lưu
    python data_merge_api.py --no-feature-select  # Bỏ qua feature selection
"""

import os
import sys
import argparse
import time
import tempfile
import shutil
import warnings
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# ─── IMPORT FEATURE PIPELINE ─────────────────────────────────────────────────
try:
    from feature_pipeline import build_features as _build_features_pipeline
    _PIPELINE_AVAILABLE = True
except ImportError:
    _PIPELINE_AVAILABLE = False
    print("WARN: feature_pipeline.py chưa có — bỏ qua pipeline features")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
LAT, LON      = 16.4697, 107.5859
_BD           = os.path.dirname(os.path.abspath(__file__))
HOURLY_CSV    = os.path.join(_BD, "data", "oiko_hue_2015_to_2025.csv")
OUTPUT_CSV    = os.path.join(_BD, "data", "oiko_hue_2015_2025.csv")
TIMEZONE      = "Asia/Bangkok"
CHUNK_DAYS    = 365
TRAIN_START   = "2015-01-01"
TRAIN_END     = "2025-01-01"

# 5 biến gốc trong file hourly
ORIG_COL_MAP = {
    'temperature (degC)'          : 'temperature',
    'dewpoint_temperature (degC)' : 'dewpoint_temperature',
    'relative_humidity (0-1)'     : 'relative_humidity',
    'wind_speed (m/s)'            : 'wind_speed',
    'wind_direction (deg)'        : 'wind_direction',
}

# 10 biến input model gốc
BASE_INPUT_COLS = [
    'temperature', 'dewpoint_temperature', 'relative_humidity',
    'wind_speed', 'wind_direction', 'precipitation',
    'cloud_cover', 'pressure', 'wind_gust', 'uv_index',
]

# 11 biến mới cần lấy thêm từ API
NEW_API_COLS = [
    'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
    'wind_u_component_10m', 'wind_v_component_10m',
]

# Tổng 22 biến input model
ALL_INPUT_COLS = BASE_INPUT_COLS + NEW_API_COLS

# precipitation_probability: KHÔNG phải input của model, nhưng lưu vào CSV
# để hiển thị và đánh giá → tính từ precipitation + humidity sau merge
CSV_EXTRA_COLS = ['precipitation_probability']

# Biến API cần từ fetch_enriched_daily (5 gốc + 11 mới)
API_NEW_COLS = [
    'precipitation', 'cloud_cover', 'pressure', 'wind_gust', 'uv_index',
] + NEW_API_COLS

# Cột xóa — GIỮ LẠI precipitation_probability để model có thể học
REMOVE_COLS = [
    'weather_icon', 'weather_condition',
    'precipitation_accumulated', 'weather_code',
]

# Multi-horizon: dự báo t+1, t+3, t+7, t+14, t+30
HORIZONS = [1, 3, 7, 14, 30]

# Thứ tự cột cuối (chuẩn)
FINAL_COL_ORDER = [
    'datetime',
    # Time features
    'year', 'month', 'day', 'dayofyear', 'week_of_year', 'season',
    'sin_month', 'cos_month', 'sin_doy', 'cos_doy',
    # 10 biến input gốc
    'temperature', 'dewpoint_temperature', 'relative_humidity', 'pressure',
    'wind_speed', 'wind_direction', 'wind_gust',
    'cloud_cover', 'uv_index', 'precipitation',
    # Xác suất mưa (tính từ precipitation + humidity, lưu để hiển thị)
    'precipitation_probability',
    # 11 biến mới
    'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
    'wind_u_component_10m', 'wind_v_component_10m',
    # Alerts
    'storm', 'heavy_rain', 'heatwave', 'lightning', 'flood_risk',
    # Pressure change nhiều mức (proxy daily)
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
    # Baseline
    'temp_baseline_clim', 'precip_baseline_clim',
    # Multi-horizon targets
    'temp_t1', 'temp_t3', 'temp_t7', 'temp_t14', 'temp_t30',
    'precip_t1', 'precip_t3', 'precip_t7', 'precip_t14', 'precip_t30',
]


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


# ─── STEP 1: LOAD & RESAMPLE HOURLY -> DAILY ─────────────────────────────────

def load_hourly_and_resample(csv_path: str) -> pd.DataFrame:
    print(f"Đọc file hourly: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print(f"  Rows hourly: {len(df):,}")

    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    else:
        raise ValueError("Không tìm thấy cột datetime trong file hourly.")

    df = df.dropna(subset=['datetime']).sort_values('datetime')

    avail_orig = {k: v for k, v in ORIG_COL_MAP.items() if k in df.columns}
    missing    = [k for k in ORIG_COL_MAP if k not in df.columns]
    if missing:
        print(f"  WARN: Không tìm thấy cột: {missing}")

    numeric_orig = list(avail_orig.keys())
    df_num = df[numeric_orig].copy()
    for col in numeric_orig:
        df_num[col] = pd.to_numeric(df_num[col], errors='coerce')

    df_num.index = df['datetime']
    daily = df_num.resample('D').mean()
    daily = daily.rename(columns=avail_orig)

    if 'relative_humidity' in daily.columns:
        if daily['relative_humidity'].max() <= 1.5:
            daily['relative_humidity'] = daily['relative_humidity'] * 100
            print("  relative_humidity: chuyển 0-1 → 0-100 (%)")

    daily = daily.reset_index()
    daily['datetime'] = pd.to_datetime(daily['datetime']).dt.normalize()
    daily = daily[
        (daily['datetime'] >= TRAIN_START) &
        (daily['datetime'] <= TRAIN_END)
    ].reset_index(drop=True)

    print(f"  Daily sau resample: {len(daily):,} ngày "
          f"| {daily['datetime'].min().date()} → {daily['datetime'].max().date()}")
    return daily


# ─── STEP 2: FETCH BIẾN MỚI TỪ API ──────────────────────────────────────────

def fetch_api_chunks(start_date: str, end_date: str) -> pd.DataFrame:
    """Lấy 22 biến (5 gốc + 11 mới + phụ) từ Archive API theo chunk năm."""
    from weather_api import fetch_enriched_daily, OpenMeteoError

    start   = datetime.strptime(start_date, '%Y-%m-%d').date()
    end     = datetime.strptime(end_date,   '%Y-%m-%d').date()
    arc_lim = datetime.now().date() - timedelta(days=5)
    if end > arc_lim:
        print(f"  API archive limit: {end} → {arc_lim}")
        end = arc_lim

    total = (end - start).days
    print(f"\nFetch API: {start} → {end} (~{total} ngày, chunk {CHUNK_DAYS}d)")

    chunks, current = [], start
    while current <= end:
        chunk_end = min(current + timedelta(days=CHUNK_DAYS - 1), end)
        print(f"  → {current} → {chunk_end}", end="", flush=True)
        try:
            df_c = fetch_enriched_daily(
                LAT, LON,
                current.strftime('%Y-%m-%d'),
                chunk_end.strftime('%Y-%m-%d'),
                timezone=TIMEZONE
            )
            chunks.append(df_c)
            print(f" OK ({len(df_c)}d | {len(df_c.columns)} cols)")
        except Exception as e:
            print(f" WARN: {e}")
        time.sleep(2)
        current = chunk_end + timedelta(days=1)

    if not chunks:
        raise RuntimeError("Không lấy được dữ liệu từ API.")

    df_api = (pd.concat(chunks, ignore_index=True)
                .drop_duplicates(subset='datetime')
                .sort_values('datetime')
                .reset_index(drop=True))
    df_api['datetime'] = pd.to_datetime(df_api['datetime']).dt.normalize()
    print(f"\nAPI: {len(df_api):,} ngày | Cột: {list(df_api.columns)}")
    return df_api


# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time features phong phú: cơ bản + cyclical encoding."""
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

    # Cyclical encoding (cho model nhận diện chu kỳ tốt hơn)
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12.0)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12.0)
    df['sin_doy']   = np.sin(2 * np.pi * df['dayofyear'] / 365.0)
    df['cos_doy']   = np.cos(2 * np.pi * df['dayofyear'] / 365.0)

    print("  ✅ Time features: year/month/day/doy/week/season + sin/cos cyclical")
    return df


def add_lag_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag + rolling features đầy đủ cho temperature, precipitation, pressure, wind, humidity."""

    # Temperature
    if 'temperature' in df.columns:
        for lag in [1, 2, 3, 7]:
            df[f'temp_lag{lag}'] = df['temperature'].shift(lag)
        for win in [3, 7, 14, 30]:
            df[f'temp_roll{win}'] = df['temperature'].rolling(win, min_periods=1).mean()

    # Precipitation
    if 'precipitation' in df.columns:
        for lag in [1, 2, 3]:
            df[f'precip_lag{lag}'] = df['precipitation'].shift(lag)
        for win in [3, 7, 14, 30]:
            df[f'precip_roll{win}'] = df['precipitation'].rolling(win, min_periods=1).mean()

    # Pressure (quan trọng cho dự báo)
    if 'pressure' in df.columns:
        for lag in [1, 2, 3]:
            df[f'pressure_lag{lag}'] = df['pressure'].shift(lag)
        for win in [3, 7]:
            df[f'pressure_roll{win}'] = df['pressure'].rolling(win, min_periods=1).mean()

    # Humidity
    if 'relative_humidity' in df.columns:
        df['humidity_lag1'] = df['relative_humidity'].shift(1)

    # Wind
    if 'wind_speed' in df.columns:
        df['wind_lag1'] = df['wind_speed'].shift(1)
        df['wind_lag2'] = df['wind_speed'].shift(2)
        for win in [3, 7]:
            df[f'wind_roll{win}'] = df['wind_speed'].rolling(win, min_periods=1).mean()

    print("  ✅ Lag: temp(1/2/3/7), precip(1/2/3), pressure(1/2/3), humidity(1), wind(1/2)")
    print("  ✅ Rolling: temp(3/7/14/30), precip(3/7/14/30), pressure(3/7), wind(3/7)")
    return df


def add_pressure_change(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pressure change nhiều mức (proxy daily từ daily data):
      - pressure_change_1d: áp suất thay đổi so với hôm qua
      - pressure_change_3d: so với 3 ngày trước
      - pressure_change_7d: so với 7 ngày trước
    """
    if 'pressure' not in df.columns:
        return df

    df['pressure_change_1d'] = df['pressure'].diff(1)
    df['pressure_change_3d'] = df['pressure'].diff(3)
    df['pressure_change_7d'] = df['pressure'].diff(7)

    print("  ✅ Pressure change: 1d, 3d, 7d")
    return df


def add_multi_horizon_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-horizon targets: t+1, t+3, t+7, t+14, t+30
    Cho cả temperature và precipitation.
    """
    if 'temperature' in df.columns:
        for h in HORIZONS:
            df[f'temp_t{h}'] = df['temperature'].shift(-h)

    if 'precipitation' in df.columns:
        for h in HORIZONS:
            df[f'precip_t{h}'] = df['precipitation'].shift(-h)

    print(f"  ✅ Multi-horizon targets: t+{HORIZONS} cho temperature, precipitation")
    return df


def add_baseline_climatology(df: pd.DataFrame) -> pd.DataFrame:
    """
    Baseline: climatology mean theo (month, day) cho temperature và precipitation.
    Đây là baseline đơn giản nhất để so sánh với model.
    """
    if 'temperature' not in df.columns:
        return df

    df['md_key'] = df['datetime'].dt.strftime('%m-%d')

    # Tính climatology mean
    clim_temp   = df.groupby('md_key')['temperature'].transform('mean')
    df['temp_baseline_clim'] = clim_temp.round(3)

    if 'precipitation' in df.columns:
        clim_precip = df.groupby('md_key')['precipitation'].transform('mean')
        df['precip_baseline_clim'] = clim_precip.round(3)

    df = df.drop(columns=['md_key'], errors='ignore')

    # Đánh giá baseline vs actual (chỉ thông tin)
    if 'temperature' in df.columns and 'temp_baseline_clim' in df.columns:
        compute_metrics(df['temperature'], df['temp_baseline_clim'],
                        "Baseline Climatology (temperature)")

    print("  ✅ Baseline: climatology mean theo month+day")
    return df


def _select_features_mutual_info(df: pd.DataFrame,
                                  target_col: str = 'temperature',
                                  keep_top: int = 40,
                                  exclude_cols: list = None) -> list:
    """
    Feature selection dựa trên mutual information.
    Trả về list tên features được giữ lại.
    Fallback về tất cả features nếu sklearn không có.
    """
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        print("  [feature_selection] sklearn không có, bỏ qua")
        return None

    if exclude_cols is None:
        exclude_cols = []

    # Tất cả biến số không phải target/datetime/key
    skip = {target_col, 'datetime'} | set(exclude_cols)
    # Bỏ qua multi-horizon targets và baseline (chúng phụ thuộc target)
    skip.update({f'temp_t{h}' for h in HORIZONS})
    skip.update({f'precip_t{h}' for h in HORIZONS})
    skip.update({'temp_baseline_clim', 'precip_baseline_clim'})

    feat_cols = [c for c in df.columns
                 if c not in skip
                 and pd.api.types.is_numeric_dtype(df[c])
                 and df[c].notna().sum() > 10]

    df_sel = df[feat_cols + [target_col]].dropna()
    if len(df_sel) < 50:
        print("  [feature_selection] Quá ít dữ liệu, bỏ qua")
        return None

    X = df_sel[feat_cols].values
    y = df_sel[target_col].values

    mi = mutual_info_regression(X, y, random_state=42)
    mi_series = pd.Series(mi, index=feat_cols).sort_values(ascending=False)

    selected = mi_series.head(keep_top).index.tolist()
    print(f"  ✅ Feature selection MI: giữ top {len(selected)}/{len(feat_cols)} features")
    print(f"     Top 10: {selected[:10]}")
    return selected


# ─── TÍNH PRECIPITATION_PROBABILITY ─────────────────────────────────────────

def _add_precip_probability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính precipitation_probability từ precipitation + relative_humidity.

    Công thức (dựa trên weather_api._calc_precip_prob):
      - Khi có mưa (rain > 0):
          hours_est = min(rain * 0.8, 24)          ← ước tính số giờ mưa
          ph  = hours_est / 24 * 100               ← tỷ lệ giờ mưa
          pp  = clip(rain / 10 * 40 + 50, 50, 95)  ← XS từ lượng mưa
          prob = ph * 0.5 + pp * 0.5
      - Khi không mưa:
          prob = clip(rh / 100 * 20, 5, 20)        ← nền từ độ ẩm

    Kết quả: 0–100 %
    """
    df = df.copy()
    prec = pd.to_numeric(df.get('precipitation', 0), errors='coerce').fillna(0)
    rh   = pd.to_numeric(df.get('relative_humidity', 70), errors='coerce').fillna(70)

    prob = pd.Series(0.0, index=df.index)

    mask = prec > 0
    hours_est        = (prec * 0.8).clip(0, 24)
    ph               = (hours_est / 24.0 * 100).clip(0, 100)
    pp               = (prec / 10.0 * 40 + 50).clip(50, 95)
    prob[mask]       = (ph[mask] * 0.5 + pp[mask] * 0.5).clip(5, 99)
    base             = (rh / 100.0 * 20).clip(5, 20)
    prob[~mask]      = base[~mask]

    df['precipitation_probability'] = prob.round(1)
    return df

def merge_and_save(df_daily: pd.DataFrame, df_api: pd.DataFrame,
                   output_path: str,
                   apply_feature_selection: bool = True) -> pd.DataFrame:
    """
    Merge df_daily + df_api, tạo full features, lưu CSV.
    """
    print(f"\nMerge {len(df_daily):,} ngày daily + {len(df_api):,} ngày API...")

    # Lấy cột API cần thiết
    api_need = ['datetime'] + API_NEW_COLS + [
        'storm', 'heavy_rain', 'heatwave', 'lightning', 'flood_risk'
    ]
    df_api_sub = df_api[[c for c in api_need if c in df_api.columns]].copy()

    df = df_daily.merge(df_api_sub, on='datetime', how='left', suffixes=('', '_api'))

    # Xử lý biến API mới (ưu tiên API, fallback về cột gốc nếu có)
    for col in API_NEW_COLS:
        col_api = col + '_api'
        if col not in df.columns:
            df[col] = df[col_api] if col_api in df.columns else np.nan
        else:
            if col_api in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].fillna(df[col_api])

    df = df.drop(columns=[c for c in df.columns if c.endswith('_api')], errors='ignore')

    # Xóa cột không cần
    df = df.drop(columns=[c for c in REMOVE_COLS if c in df.columns], errors='ignore')

    # Fix datetime
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)

    # ── FEATURE ENGINEERING ────────────────────────────────────────────────────
    print("\n  === Feature Engineering ===")

    # 1. Time features
    df = add_time_features(df)

    # 2. Pressure change nhiều mức (TRƯỚC lag để có giá trị diff đúng)
    df = add_pressure_change(df)

    # 3. Lag & Rolling features
    df = add_lag_rolling_features(df)

    # 4. Baseline climatology
    df = add_baseline_climatology(df)

    # 5. Multi-horizon targets
    df = add_multi_horizon_targets(df)

    # 6. Tính precipitation_probability từ precipitation + relative_humidity
    #    (công thức vật lý — không cần từ API vì API đã xóa hoặc không nhất quán)
    print("  === Tính precipitation_probability ===")
    df = _add_precip_probability(df)
    print(f"  ✅ precipitation_probability: min={df['precipitation_probability'].min():.1f}% "
          f"| max={df['precipitation_probability'].max():.1f}% "
          f"| mean={df['precipitation_probability'].mean():.1f}%")

    # 6. Pipeline features bổ sung (từ feature_pipeline.py)
    if _PIPELINE_AVAILABLE:
        print("  Chạy build_features pipeline (feature_pipeline.py)...")
        try:
            # Cần có cột datetime ở dạng thường (không phải index)
            _df_tmp = df.copy()
            if 'datetime' not in _df_tmp.columns and hasattr(_df_tmp.index, 'to_series'):
                _df_tmp['datetime'] = _df_tmp.index
            _df_pipe, _pipe_cols = _build_features_pipeline(_df_tmp, mode='train')
            # Chỉ thêm các cột MỚI từ pipeline không trùng lặp
            _new_cols = [c for c in _pipe_cols if c not in df.columns]
            if _new_cols:
                _df_pipe_reset = _df_pipe.reset_index()
                if 'index' in _df_pipe_reset.columns:
                    _df_pipe_reset = _df_pipe_reset.rename(columns={'index': 'datetime'})
                _df_pipe_reset['datetime'] = pd.to_datetime(_df_pipe_reset['datetime'])
                df = df.merge(
                    _df_pipe_reset[['datetime'] + _new_cols],
                    on='datetime', how='left', suffixes=('', '_pipe')
                )
                print(f"  ✅ Pipeline features: thêm {len(_new_cols)} cols mới")
            else:
                print("  ✅ Pipeline features: không có cột mới (đã có sẵn)")
        except Exception as _e:
            print(f"  WARN: pipeline features thất bại: {_e}")

    # ── FILL NaN cho 22 biến input ─────────────────────────────────────────────
    print("\n  === Fill NaN ===")
    for col in ALL_INPUT_COLS:
        if col not in df.columns:
            print(f"  WARN: Cột '{col}' chưa có → điền 0")
            df[col] = 0.0
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].interpolate(method='linear', limit_direction='both').ffill().bfill()
        if df[col].isna().any():
            valid = df[col].dropna()
            fill  = float(valid.median()) if len(valid) > 0 else 0.0
            df[col] = df[col].fillna(fill)
            print(f"  '{col}': fill median={fill:.3f}")

    # Kiểm tra NaN tổng
    nan_report = {c: int(df[c].isna().sum()) for c in ALL_INPUT_COLS if c in df.columns}
    total_nan  = sum(nan_report.values())
    if total_nan > 0:
        print(f"  WARN: Còn NaN: {nan_report}")
    else:
        print(f"  ✅ Không còn NaN trong {len(ALL_INPUT_COLS)} biến input")

    # ── OUTLIER xử lý (IQR cap) ───────────────────────────────────────────────
    print("\n  === Xử lý Outlier (IQR k=3) ===")
    cap_cols = [c for c in ALL_INPUT_COLS
                if c in df.columns and c not in ('wind_direction',)]
    for col in cap_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - 3.0 * iqr
        hi = q3 + 3.0 * iqr
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_out > 0:
            print(f"  {col}: cap {n_out} outlier vào [{lo:.2f}, {hi:.2f}]")
        df[col] = df[col].clip(lower=lo, upper=hi)

    # ── FEATURE SELECTION (tùy chọn) ──────────────────────────────────────────
    selected_features = None
    if apply_feature_selection:
        print("\n  === Feature Selection (Mutual Information) ===")
        selected_features = _select_features_mutual_info(
            df, target_col='temperature', keep_top=40)

    # ── SẮP XẾP CỘT ───────────────────────────────────────────────────────────
    final_cols = [c for c in FINAL_COL_ORDER if c in df.columns]
    extra_cols = [c for c in df.columns if c not in FINAL_COL_ORDER and c != 'datetime']
    df_out = df[final_cols + extra_cols].copy()

    # Thêm cột feature_importance_rank nếu có feature selection
    if selected_features:
        df_out['_selected_features'] = ','.join(selected_features)

    # ── GHI FILE ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    dir_name = os.path.dirname(os.path.abspath(output_path))
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix='.csv.tmp')
        os.close(fd)
        df_out.to_csv(tmp_path, index=False, encoding='utf-8-sig')
        shutil.move(tmp_path, output_path)
        tmp_path = None
    except PermissionError:
        base, ext = os.path.splitext(output_path)
        fallback  = base + "_merged" + ext
        print(f"  PermissionError → lưu vào: {fallback}")
        df_out.to_csv(fallback, index=False, encoding='utf-8-sig')
        output_path = fallback
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except Exception: pass

    print(f"\n✅ Đã lưu: {output_path}")
    print(f"  Số ngày : {len(df_out):,}")
    print(f"  Khoảng  : {df_out['datetime'].min().date()} → {df_out['datetime'].max().date()}")
    print(f"  Cột     : {len(df_out.columns)} cột")
    _print_stats(df_out)
    return df_out


def _print_stats(df: pd.DataFrame):
    print("\nThống kê biến input:")
    for col in ALL_INPUT_COLS:
        if col in df.columns:
            s = df[col].dropna()
            if len(s):
                print(f"  {col:<30}: min={s.min():.2f} | mean={s.mean():.2f} "
                      f"| max={s.max():.2f} | null={df[col].isna().sum()}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Tạo data/oiko_hue_2015_2025.csv đầy đủ 22 biến input + features'
    )
    parser.add_argument('--hourly',  default=HOURLY_CSV)
    parser.add_argument('--output',  default=OUTPUT_CSV)
    parser.add_argument('--year',    type=int, default=None)
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--no-feature-select', action='store_true',
                        help='Bỏ qua feature selection (nhanh hơn)')
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("=" * 70)
    print("DATA MERGE v4 — Tạo file daily 22 biến input + extended features")
    print(f"  Hourly CSV gốc : {args.hourly}")
    print(f"  Output daily   : {args.output}")
    print(f"  10 biến gốc    : {BASE_INPUT_COLS}")
    print(f"  11 biến mới    : {NEW_API_COLS}")
    print(f"  Khoảng dữ liệu : {TRAIN_START} → {TRAIN_END}")
    print(f"  Multi-horizon  : t+{HORIZONS}")
    print(f"  Feature select : {not args.no_feature_select}")
    print("=" * 70)

    if not os.path.exists(args.hourly):
        print(f"Không tìm thấy file: {args.hourly}")
        sys.exit(1)

    fetch_start = TRAIN_START
    fetch_end   = TRAIN_END
    if args.year:
        fetch_start = f"{args.year}-01-01"
        fetch_end   = f"{args.year}-12-31"
        print(f"Chỉ fetch năm {args.year}")

    df_daily = load_hourly_and_resample(args.hourly)
    if args.year:
        df_daily = df_daily[
            (df_daily['datetime'] >= fetch_start) &
            (df_daily['datetime'] <= fetch_end)
        ].reset_index(drop=True)

    df_api = fetch_api_chunks(fetch_start, fetch_end)

    if args.no_save:
        print("\n--no-save: chỉ kiểm tra, không lưu file")
        print(f"  Daily shape: {df_daily.shape}")
        print(f"  API shape  : {df_api.shape}")
        print(f"  API cols   : {list(df_api.columns)}")
        return

    apply_fs = not args.no_feature_select
    merge_and_save(df_daily, df_api, args.output,
                   apply_feature_selection=apply_fs)

    print("\n" + "=" * 70)
    print("HOÀN TẤT!")
    print(f"\nBước tiếp theo:")
    print(f"  python train_monthly.py       # Train CNN+LSTM (22 biến)")
    print("=" * 70)


if __name__ == '__main__':
    main()