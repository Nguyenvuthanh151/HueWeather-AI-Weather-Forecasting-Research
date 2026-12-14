"""
train_monthly.py — CNN 1D + LSTM + Ensemble | 22 input → 6 output (v4)

Input model (22 biến):
    10 biến gốc:
        temperature, dewpoint_temperature, relative_humidity,
        wind_speed, wind_direction, precipitation,
        cloud_cover, pressure, wind_gust, uv_index
    11 biến mới:
        shortwave_radiation, direct_radiation, diffuse_radiation,
        cloudcover_low, cloudcover_mid, cloudcover_high,
        visibility, soil_temperature_0cm, soil_moisture_0_1cm,
        wind_u_component_10m, wind_v_component_10m
    (+1 fallback tới 10 biến nếu CSV chưa có 11 biến mới)

Output model (6 biến):
    temperature, precipitation, wind_speed, wind_direction, wind_gust, uv_index

Đặc điểm mới (v4):
  - Ensemble: CNN-LSTM chính + LightGBM/XGBoost fallback (nếu có sklearn)
  - Uncertainty: Monte Carlo Dropout (N=30 forward passes)
  - Multi-horizon targets: t+1, t+3, t+7, t+14, t+30
  - Pressure change nhiều mức: 1d, 3d, 7d
  - Baseline climatology (so sánh)
  - Feature selection (mutual info)
  - Metrics đầy đủ: MAE, RMSE, MAPE, R2

Dữ liệu: oiko_hue_2015_2025.csv | 2015-01-01 → 2025-01-01
Train/Val/Test: 70% / 15% / 15% (chronological)

Usage:
    python train_monthly.py              # Train + đánh giá
    python train_monthly.py --quick      # 5 epochs (test nhanh)
    python train_monthly.py --plot       # Xuất biểu đồ sau train
    python train_monthly.py --no-ensemble  # Bỏ ensemble
"""

import os
import json
import warnings
from datetime import datetime
import argparse
import numpy as np
import pandas as pd
import joblib
import math
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Conv1D, MaxPooling1D, LSTM, Dense,
                                      Dropout, Input, BatchNormalization)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')

# ─── IMPORT FEATURE PIPELINE ─────────────────────────────────────────────────
try:
    from feature_pipeline import build_features as _fp_build, load_feature_cols as _fp_load
    _FP_AVAILABLE = True
except ImportError:
    _FP_AVAILABLE = False

# ─── CONFIG ──────────────────────────────────────────────────────────────────
_BD = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(_BD, "data", "oiko_hue_2015_2025.csv")
MODEL_DIR   = os.path.join(_BD, "model")
PLOTS_DIR   = os.path.join(_BD, "outputs", "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("outputs", exist_ok=True)

SEQ_LEN          = 30
TRAIN_RATIO      = 0.70
VAL_RATIO        = 0.15
MC_SAMPLES       = 30        # Monte Carlo Dropout passes
HORIZONS         = [1, 3, 7, 14, 30]

LAT, LON    = 16.4697, 107.5859
TRAIN_START = "2015-01-01"
TRAIN_END   = "2025-01-01"
FEATURE     = "temperature (degC)"

# 10 biến gốc
BASE_FEATURES = [
    'temperature', 'dewpoint_temperature', 'relative_humidity',
    'wind_speed', 'wind_direction', 'precipitation',
    'cloud_cover', 'pressure', 'wind_gust', 'uv_index',
]

# 11 biến mới
NEW_FEATURES = [
    'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
    'wind_u_component_10m', 'wind_v_component_10m',
]

# Tất cả 22 biến — sẽ fallback về 10 nếu CSV chưa có biến mới
ALL_MODEL_FEATURES = BASE_FEATURES + NEW_FEATURES

# 7 biến output (thêm precipitation_probability)
MODEL_TARGETS = [
    'temperature', 'precipitation', 'precipitation_probability',
    'wind_speed', 'wind_direction', 'wind_gust', 'uv_index',
]

# Alias tương thích ngược
MULTI_FEATURES = ALL_MODEL_FEATURES
MULTI_TARGETS  = MODEL_TARGETS
MODEL_FEATURES = ALL_MODEL_FEATURES  # dùng trong app.py

# ─── PHYSICAL BOUNDS ─────────────────────────────────────────────────────────

_PHYSICAL_BOUNDS = {
    'temperature':              (5.0,    42.0),
    'dewpoint_temperature':     (0.0,    35.0),
    'relative_humidity':        (20.0,  100.0),
    'wind_speed':               (0.0,    25.0),
    'wind_direction':           (0.0,   360.0),
    'precipitation':            (0.0,   400.0),
    'precipitation_probability':(0.0,   100.0),
    'cloud_cover':              (0.0,   100.0),
    'pressure':                 (970.0, 1040.0),
    'wind_gust':                (0.0,   130.0),
    'uv_index':                 (0.0,    12.0),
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


# ─── DATA CLEANING ───────────────────────────────────────────────────────────

def _fill_nan_series(s):
    s = pd.to_numeric(s, errors='coerce')
    s = s.interpolate(method='linear', limit_direction='both').ffill().bfill()
    if s.isna().any():
        med = s.median()
        s = s.fillna(med if pd.notna(med) else 0.0)
    return s


def _fix_datetime(df, verbose=True):
    df = df.copy()
    if 'datetime' not in df.columns:
        return df
    before = str(df['datetime'].dtype)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    after = str(df['datetime'].dtype)
    if verbose and before != after:
        print(f"  [fix_datetime] {before} → {after}")
    df = df.dropna(subset=['datetime']).reset_index(drop=True)
    return df


def _add_time_features(df):
    """Time features phong phú + cyclical encoding."""
    df = df.copy()
    if 'datetime' not in df.columns:
        return df
    df["year"]         = df["datetime"].dt.year
    df["month"]        = df["datetime"].dt.month
    df["day"]          = df["datetime"].dt.day
    df["dayofyear"]    = df["datetime"].dt.dayofyear
    df["week_of_year"] = df["datetime"].dt.isocalendar().week.astype(int)

    def _season(m):
        if m in (2, 3, 4):    return 1
        elif m in (5, 6, 7):  return 2
        elif m in (8, 9, 10): return 3
        else:                 return 4

    df["season"]    = df["month"].apply(_season)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0).round(6)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0).round(6)
    df["sin_doy"]   = np.sin(2 * np.pi * df["dayofyear"] / 365.0).round(6)
    df["cos_doy"]   = np.cos(2 * np.pi * df["dayofyear"] / 365.0).round(6)
    return df


def _add_pressure_change(df):
    """Pressure change nhiều mức: 1d, 3d, 7d."""
    if 'pressure' not in df.columns:
        return df
    df['pressure_change_1d'] = df['pressure'].diff(1)
    df['pressure_change_3d'] = df['pressure'].diff(3)
    df['pressure_change_7d'] = df['pressure'].diff(7)
    return df


def _add_lag_rolling(df):
    """Lag + rolling đầy đủ cho tất cả biến quan trọng."""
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
    return df


def _add_baseline_climatology(df):
    """Baseline climatology mean theo (month, day)."""
    if 'datetime' not in df.columns or 'temperature' not in df.columns:
        return df
    df['_md_key'] = df['datetime'].dt.strftime('%m-%d')
    df['temp_baseline_clim'] = df.groupby('_md_key')['temperature'].transform('mean').round(3)
    if 'precipitation' in df.columns:
        df['precip_baseline_clim'] = df.groupby('_md_key')['precipitation'].transform('mean').round(3)
    df = df.drop(columns=['_md_key'], errors='ignore')
    return df


def _clean_train_val_test_split(df, cols, train_ratio=0.70, val_ratio=0.15,
                                  seq_len=30, verbose=True):
    """
    Làm sạch + chia 70/15/15 với đầy đủ features mới:
      - Time features (basic + cyclical)
      - Pressure change (1d/3d/7d)
      - Lag & Rolling mở rộng
      - Baseline climatology
      - Fill NaN → Clip → IQR cap (bound từ TRAIN)
    """
    df = df.copy()
    df = _fix_datetime(df, verbose=verbose)
    df = df.sort_values('datetime').reset_index(drop=True)

    # Feature engineering
    df = _add_time_features(df)
    df = _add_pressure_change(df)
    df = _add_lag_rolling(df)
    df = _add_baseline_climatology(df)

    if verbose:
        print("  [features] ✅ time, pressure_change(1/3/7d), lag/roll mở rộng, baseline")

    # Fill NaN
    for col in cols:
        if col in df.columns and df[col].isna().any():
            df[col] = _fill_nan_series(df[col])

    # Clip vật lý
    for col, (lo, hi) in _PHYSICAL_BOUNDS.items():
        if col in df.columns:
            n_clip = ((df[col] < lo) | (df[col] > hi)).sum()
            if n_clip > 0 and verbose:
                print(f"  [clip] {col}: {n_clip} giá trị ngoài [{lo}, {hi}]")
            df[col] = df[col].clip(lower=lo, upper=hi)

    # Split 70 / 15 / 15
    n = len(df)
    n_train = min(int(n * train_ratio), n - 2 * seq_len - 2)
    n_val   = min(int(n * val_ratio),   n - n_train - seq_len - 1)

    df_train = df.iloc[:n_train].copy().reset_index(drop=True)
    df_val   = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
    df_test  = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

    if verbose:
        print(f"  [split 70/15/15] Train: {len(df_train):,} "
              f"({df_train['datetime'].iloc[0].date()} → {df_train['datetime'].iloc[-1].date()})")
        print(f"  [split 70/15/15] Val  : {len(df_val):,} "
              f"({df_val['datetime'].iloc[0].date()} → {df_val['datetime'].iloc[-1].date()})")
        print(f"  [split 70/15/15] Test : {len(df_test):,} "
              f"({df_test['datetime'].iloc[0].date()} → {df_test['datetime'].iloc[-1].date()})")

    # Cap IQR — bound từ TRAIN, apply lên val+test
    no_cap = {'wind_direction', 'precipitation'}
    for col in cols:
        if col not in df_train.columns or col in no_cap:
            continue
        q1, q3 = df_train[col].quantile(0.25), df_train[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        for dset in [df_train, df_val, df_test]:
            dset[col] = dset[col].clip(lower=lo, upper=hi)

    return df_train, df_val, df_test


# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_and_prepare_data(csv_path=CSV_PATH, use_api=False):
    """Temperature only — giữ tương thích ngược."""
    if use_api:
        from weather_api import fetch_monthly_mean_temperature
        end   = datetime.today().strftime('%Y-%m-%d')
        start = (datetime.today().replace(year=datetime.today().year - 10)).strftime('%Y-%m-%d')
        try:
            df = fetch_monthly_mean_temperature(LAT, LON, start, end)
            df = df.rename(columns={'temperature_mean': FEATURE})
            daily_data = []
            for _, row in df.iterrows():
                daily_data.extend([row[FEATURE]] * 30)
            dates = pd.date_range(start=df['datetime'].min(), periods=len(daily_data), freq='D')
            return pd.DataFrame({'datetime': dates, FEATURE: daily_data})
        except Exception as e:
            print(f"API Error: {e} → fallback CSV")

    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    else:
        raise ValueError('No datetime column')

    df = df.sort_values('datetime').reset_index(drop=True)
    if FEATURE in df.columns:
        temp_col = FEATURE
    elif 'temperature' in df.columns:
        df[FEATURE] = pd.to_numeric(df['temperature'], errors='coerce')
        temp_col = FEATURE
    else:
        raise ValueError('No temperature column')

    df = df.set_index('datetime')
    daily = df[temp_col].resample('D').mean().interpolate(method='time').ffill().bfill()
    daily = daily.to_frame(name=FEATURE).reset_index()
    daily = daily[(daily['datetime'] >= TRAIN_START) & (daily['datetime'] <= TRAIN_END)].reset_index(drop=True)
    print(f"Loaded {len(daily)} days | {daily['datetime'].min().date()} → {daily['datetime'].max().date()}")
    return daily


def load_model_data(csv_path=CSV_PATH):
    """
    Load dữ liệu cho CNN+LSTM (22 biến input, 6 output).
    Tự động fallback về 10 biến nếu CSV chưa có 11 biến mới.
    """
    print(f"Load model data: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    else:
        raise ValueError("No datetime column")
    print(f"  datetime dtype: {df['datetime'].dtype}")

    drop_cols = ['weather_icon', 'weather_condition',
                 'precipitation_accumulated', 'weather_code']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
    df = df[(df['datetime'] >= TRAIN_START) & (df['datetime'] <= TRAIN_END)].reset_index(drop=True)
    print(f"  Range: {df['datetime'].min().date()} → {df['datetime'].max().date()} ({len(df):,} rows)")

    # Xác định features có sẵn (22 hoặc 10)
    avail_new = [c for c in NEW_FEATURES if c in df.columns]
    if len(avail_new) >= 5:
        use_features = ALL_MODEL_FEATURES
        print(f"  Dùng 22 biến input ({len(avail_new)} biến mới có sẵn)")
    else:
        use_features = BASE_FEATURES
        print(f"  ⚠️ Chỉ có {len(avail_new)} biến mới → fallback về 10 biến gốc")
        print(f"     Chạy 'python data_merge_api.py' để có đầy đủ 22 biến")

    missing_feat = [c for c in use_features if c not in df.columns]
    if missing_feat:
        print(f"  WARN: Thiếu input cols: {missing_feat}")
        for c in missing_feat:
            df[c] = np.nan

    missing_tgt = [c for c in MODEL_TARGETS if c not in df.columns]
    if missing_tgt:
        for c in missing_tgt:
            df[c] = np.nan

    all_cols = list(dict.fromkeys(use_features + MODEL_TARGETS))
    for col in all_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df[all_cols] = df[all_cols].interpolate(method='linear', limit_direction='both').ffill().bfill()
    for col in all_cols:
        if df[col].isna().any():
            med = df[col].median()
            df[col] = df[col].fillna(med if not np.isnan(med) else 0.0)

    nan_total = sum(df[c].isna().sum() for c in all_cols)
    print(f"  NaN check: {'OK' if nan_total == 0 else f'CÒN {nan_total} NaN!'}")
    print(f"  Input  ({len(use_features)}): {use_features}")
    print(f"  Output  (6): {[c for c in MODEL_TARGETS if c in df.columns]}")

    # ── Tích hợp feature_pipeline (thêm engineered features) ──────────────────
    if _FP_AVAILABLE:
        try:
            _df_pipe, _pipe_cols = _fp_build(df.copy(), mode='train')
            _new_cols = [c for c in _pipe_cols if c not in df.columns]
            if _new_cols:
                _df_pipe_reset = _df_pipe.reset_index()
                if 'index' in _df_pipe_reset.columns:
                    _df_pipe_reset = _df_pipe_reset.rename(columns={'index': 'datetime'})
                _df_pipe_reset['datetime'] = pd.to_datetime(_df_pipe_reset['datetime'], errors='coerce')
                df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
                df = df.merge(
                    _df_pipe_reset[['datetime'] + _new_cols],
                    on='datetime', how='left', suffixes=('', '_pipe')
                )
                print(f"  [feature_pipeline] Thêm {len(_new_cols)} pipeline features")
        except Exception as _e:
            print(f"  [feature_pipeline] WARN: {_e}")

    return df


def load_and_prepare_monthly(csv_path=CSV_PATH):
    """GIỮ NGUYÊN tương thích ngược với benchmark."""
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    else:
        raise ValueError('No datetime column')
    df = df.sort_values('datetime').dropna(subset=['datetime']).reset_index(drop=True)
    if 'temperature' in df.columns:
        df[FEATURE] = df['temperature']
    df = df.set_index('datetime')
    monthly = df[FEATURE].resample('MS').mean().reset_index()
    monthly = monthly[(monthly['datetime'] >= TRAIN_START) & (monthly['datetime'] <= TRAIN_END)].reset_index(drop=True)
    return monthly


# ─── SEQUENCES ───────────────────────────────────────────────────────────────

def create_sequences(series, seq_len=SEQ_LEN):
    """Univariate. GIỮ NGUYÊN."""
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i:i+seq_len])
        y.append(series[i+seq_len])
    return np.array(X).reshape(-1, seq_len, 1), np.array(y).reshape(-1, 1)


def create_multi_sequences(features, targets, seq_len=SEQ_LEN):
    """Multi-variate sequences."""
    X, y = [], []
    for i in range(len(features) - seq_len):
        X.append(features[i:i+seq_len])
        y.append(targets[i+seq_len])
    return np.array(X), np.array(y)


# ─── MODEL BUILDERS ──────────────────────────────────────────────────────────

def build_cnn_lstm_model(seq_len=SEQ_LEN, lr=0.001):
    """Univariate CNN+LSTM. GIỮ NGUYÊN."""
    model = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=(seq_len, 1), padding='same'),
        Conv1D(64, 3, activation='relu', padding='same'),
        MaxPooling1D(2), Dropout(0.2),
        Conv1D(32, 3, activation='relu', padding='same'),
        MaxPooling1D(2), Dropout(0.2),
        LSTM(64, return_sequences=False), Dropout(0.3),
        Dense(32, activation='relu'), Dropout(0.2), Dense(1)
    ], name='CNN_LSTM_Univariate')
    model.compile(optimizer=Adam(learning_rate=lr), loss='mse', metrics=['mae'])
    return model


def build_cnn_lstm_multi_model(seq_len, n_features, n_outputs, lr=3e-4):
    """
    CNN 1D + LSTM — Multi-output với BatchNormalization.
    Input : (seq_len, n_features)   — 22 hoặc 10
    Output: (n_outputs=6)
    """
    inp = Input(shape=(seq_len, n_features), name='input')

    x = Conv1D(128, 3, activation='relu', padding='same', name='conv1d_1')(inp)
    x = BatchNormalization(name='bn1')(x)
    x = Conv1D(128, 3, activation='relu', padding='same', name='conv1d_2')(x)
    x = MaxPooling1D(2, name='maxpool_1')(x)
    x = Dropout(0.2, name='dropout_1')(x)

    x = Conv1D(64, 3, activation='relu', padding='same', name='conv1d_3')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Conv1D(64, 3, activation='relu', padding='same', name='conv1d_4')(x)
    x = MaxPooling1D(2, name='maxpool_2')(x)
    x = Dropout(0.2, name='dropout_2')(x)

    x = LSTM(128, return_sequences=True,  name='lstm_1')(x)
    x = Dropout(0.2, name='dropout_3')(x)
    x = LSTM(64,  return_sequences=False, name='lstm_2')(x)
    x = Dropout(0.3, name='dropout_4')(x)

    x = Dense(128, activation='relu', name='dense_1')(x)
    x = Dropout(0.2, name='dropout_5')(x)
    x = Dense(64,  activation='relu', name='dense_2')(x)

    out = Dense(n_outputs, name='output')(x)

    model = Model(inputs=inp, outputs=out,
                  name=f'CNN_LSTM_{n_features}in_{n_outputs}out')
    model.compile(optimizer=Adam(learning_rate=lr), loss='mse', metrics=['mae'])
    return model


def build_lstm_model(seq_len=SEQ_LEN, lr=0.001):
    """LSTM fallback. GIỮ NGUYÊN."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, 1)), Dropout(0.3),
        LSTM(32, return_sequences=False), Dropout(0.3),
        Dense(16, activation='relu'), Dropout(0.2), Dense(1)
    ], name='LSTM_Univariate')
    model.compile(optimizer=Adam(learning_rate=lr), loss='mse', metrics=['mae'])
    return model


# ─── MONTE CARLO DROPOUT (UNCERTAINTY) ───────────────────────────────────────

def mc_dropout_predict(model, X, n_samples=MC_SAMPLES):
    """
    Monte Carlo Dropout: chạy N forward passes với Dropout BẬT
    để ước tính phân phối dự báo → mean + std (uncertainty).
    Returns: (y_mean, y_std)  shape: (n_data, n_outputs)
    """
    import tensorflow as tf
    preds = []
    for _ in range(n_samples):
        # training=True để giữ Dropout bật
        p = model(X, training=True)
        preds.append(p.numpy())
    preds = np.array(preds)  # (n_samples, n_data, n_outputs)
    y_mean = preds.mean(axis=0)
    y_std  = preds.std(axis=0)
    return y_mean, y_std


# ─── ENSEMBLE (CNN-LSTM + LightGBM) ──────────────────────────────────────────

def _try_build_lgbm_ensemble(X_flat_train, y_train_flat,
                               X_flat_val,   y_val_flat,
                               feat_names=None):
    """
    Xây dựng LightGBM (hoặc XGBoost fallback) trên flat features.
    X_flat_train: (n_samples, n_features)
    y_train_flat: (n_samples,) — chỉ cho 1 target tại một thời điểm
    Returns: fitted model hoặc None
    """
    try:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=6, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, random_state=42, verbose=-1
        )
        model.fit(
            X_flat_train, y_train_flat,
            eval_set=[(X_flat_val, y_val_flat)],
            callbacks=[lgb.early_stopping(20, verbose=False),
                       lgb.log_evaluation(period=-1)]
        )
        return model, 'lgbm'
    except ImportError:
        pass
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
        )
        model.fit(X_flat_train, y_train_flat)
        return model, 'gbr'
    except Exception:
        return None, None


def build_ensemble(X_train_seq, y_train, X_val_seq, y_val,
                   target_cols, feat_cols, verbose=True):
    """
    Xây dựng ensemble models (1 LightGBM/GBR per target).
    Dùng last step của sequence làm flat feature.
    Returns: dict {col: model} hoặc {}
    """
    # Dùng mean của sequence làm flat features
    X_flat_train = X_train_seq.mean(axis=1)  # (n, n_feat)
    X_flat_val   = X_val_seq.mean(axis=1)

    ensemble_models = {}
    for i, col in enumerate(target_cols):
        yt_train = y_train[:, i] if y_train.ndim > 1 else y_train
        yt_val   = y_val[:, i]   if y_val.ndim > 1   else y_val
        m, mtype = _try_build_lgbm_ensemble(X_flat_train, yt_train,
                                              X_flat_val,   yt_val)
        if m is not None:
            ensemble_models[col] = {'model': m, 'type': mtype}
            if verbose:
                print(f"    Ensemble [{mtype}]: {col} ✅")

    return ensemble_models


def ensemble_predict(ensemble_models, X_seq, target_cols):
    """Dự báo từ ensemble models. Returns dict {col: preds}."""
    X_flat = X_seq.mean(axis=1)
    preds = {}
    for col in target_cols:
        if col in ensemble_models:
            try:
                p = ensemble_models[col]['model'].predict(X_flat)
                preds[col] = p
            except Exception:
                pass
    return preds


def blend_predictions(y_nn, y_ensemble, target_cols, alpha=0.7):
    """
    Blend neural network + ensemble: alpha * NN + (1-alpha) * Ensemble.
    Nếu không có ensemble cho col đó, dùng 100% NN.
    """
    y_blended = y_nn.copy() if isinstance(y_nn, np.ndarray) else np.array(y_nn)
    for i, col in enumerate(target_cols):
        if col in y_ensemble:
            e_pred = y_ensemble[col]
            n_pts = min(len(y_blended), len(e_pred))
            y_blended[:n_pts, i] = (alpha * y_blended[:n_pts, i] +
                                    (1 - alpha) * e_pred[:n_pts])
    return y_blended


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_mape(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(y_true, y_pred, target_cols, verbose=True):
    """MAE, RMSE, MAPE, R2 theo từng biến output."""
    metrics = {}
    if verbose:
        print("\n  Metrics trên Test set (15%):")
        print("  " + "-" * 75)
        print(f"  {'Biến':<28} {'RMSE':>7} {'MAE':>7} {'MAPE%':>7} {'R2':>7} Status")
        print("  " + "-" * 75)

    for i, col in enumerate(target_cols):
        yt = y_true[:, i] if y_true.ndim > 1 else y_true
        yp = y_pred[:, i] if y_pred.ndim > 1 else y_pred
        mask = np.isfinite(yt) & np.isfinite(yp)
        if mask.sum() < 2:
            metrics[col] = {'rmse': 0.0, 'mae': 0.0, 'mape': None, 'r2': 0.0}
            continue
        yt, yp = yt[mask], yp[mask]
        mae  = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mape = compute_mape(yt, yp)
        try:    r2 = float(r2_score(yt, yp))
        except: r2 = 0.0
        metrics[col] = {'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2}
        flag = '✅ OK' if r2 > 0 else '⚠️ CHK'
        if verbose:
            mape_s = f"{mape:>6.1f}%" if mape is not None and not np.isnan(mape) else "  N/A "
            print(f"  {col:<28}: {rmse:>7.3f} | {mae:>7.3f} | {mape_s} | {r2:>7.3f} [{flag}]")

    return metrics


# ─── API DATA (tương thích ngược) ────────────────────────────────────────────

def fetch_api_daily_data(days_back=540, progress_callback=None):
    """GIỮ NGUYÊN cho app.py."""
    import requests as _req
    from datetime import timedelta as _td, datetime as _dt
    LIVE_CSV = os.path.join(_BD, "data", "hue_weather_live.csv")
    os.makedirs("data", exist_ok=True)
    today     = _dt.now().date()
    api_end   = today - _td(days=5)
    api_start = today - _td(days=days_back)
    total_est = (api_end - api_start).days
    all_chunks, fetched, current = [], 0, api_start
    while current < api_end:
        chunk_end = min(current.replace(year=current.year + 1) - _td(days=1), api_end)
        try:
            url = (f"https://archive-api.open-meteo.com/v1/archive"
                   f"?latitude={LAT}&longitude={LON}"
                   f"&start_date={current.strftime('%Y-%m-%d')}"
                   f"&end_date={chunk_end.strftime('%Y-%m-%d')}"
                   f"&daily=temperature_2m_mean&timezone=Asia/Bangkok")
            resp = _req.get(url, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            df_c = pd.DataFrame({
                'datetime': pd.to_datetime(data['daily']['time']),
                FEATURE:    data['daily']['temperature_2m_mean'],
            }).dropna()
            all_chunks.append(df_c)
            fetched += len(df_c)
            if progress_callback:
                pct = min(int(fetched / max(total_est, 1) * 100), 99)
                progress_callback(pct, f"Đến {chunk_end} ({fetched}d)...")
        except Exception as e:
            print(f"Warn {current}→{chunk_end}: {e}")
        current = chunk_end + _td(days=1)
    if not all_chunks:
        raise RuntimeError("Cannot fetch API data.")
    df = (pd.concat(all_chunks, ignore_index=True)
            .drop_duplicates(subset='datetime').sort_values('datetime').reset_index(drop=True))
    df.to_csv(LIVE_CSV, index=False, encoding='utf-8-sig')
    return df


def train_on_api_data(quick=False, progress_callback=None, days_back=540):
    """GIỮ NGUYÊN cho app.py."""
    from datetime import timedelta as _td, datetime as _dt2
    def _cb(pct, text):
        if progress_callback: progress_callback('fetch', pct, text)
    df_live    = fetch_api_daily_data(days_back=days_back, progress_callback=_cb)
    data_start = df_live['datetime'].min().date()
    data_end   = df_live['datetime'].max().date()
    if progress_callback:
        progress_callback('fetch', 100, f"Got {len(df_live):,} days")
    temps     = df_live[FEATURE].values
    split_idx = int(len(temps) * 0.70)
    X_train, y_train = create_sequences(temps[:split_idx], SEQ_LEN)
    X_test,  y_test  = create_sequences(temps[split_idx:],  SEQ_LEN)
    scaler_X = MinMaxScaler(); scaler_y = MinMaxScaler()
    scaler_X.fit(X_train.reshape(-1, 1)); scaler_y.fit(y_train)
    X_tr_sc = scaler_X.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    y_tr_sc = scaler_y.transform(y_train)
    live_model = build_cnn_lstm_model(seq_len=SEQ_LEN)
    _epochs = 5 if quick else 200
    _batch  = 4 if quick else 16
    _cbs = [EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', patience=7, factor=0.5, min_lr=1e-6, verbose=1)]
    if progress_callback: progress_callback('train', 0, f"Training {_epochs} epochs...")
    history = live_model.fit(X_tr_sc, y_tr_sc, validation_split=0.15,
                              epochs=_epochs, batch_size=_batch, callbacks=_cbs, verbose=1)
    epochs_done = len(history.history['loss'])
    live_model.save(os.path.join(MODEL_DIR, 'cnn_lstm_live.keras'))
    joblib.dump(scaler_X, os.path.join(MODEL_DIR, 'scaler_X_live.pkl'))
    joblib.dump(scaler_y, os.path.join(MODEL_DIR, 'scaler_y_live.pkl'))
    res = {'model_type': 'CNN_1D_LSTM_Live', 'data_start': str(data_start),
           'data_end': str(data_end), 'epochs_trained': epochs_done,
           'training_date': _dt2.now().strftime('%Y-%m-%d %H:%M:%S'),
           'forecast_start': str(data_end + _td(days=1))}
    with open(os.path.join(MODEL_DIR, 'live_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    if progress_callback: progress_callback('done', 100, f"Done! {epochs_done} epochs")
    return {'df_live': df_live, 'model': live_model,
            'scaler_X': scaler_X, 'scaler_y': scaler_y,
            'split_idx': int(len(temps) * 0.70), 'epochs_done': epochs_done}


# ─── VISUALIZATION ───────────────────────────────────────────────────────────

def plot_predictions(y_true, y_pred, target_cols, test_dates=None,
                     output_dir=PLOTS_DIR, title_prefix="",
                     y_std=None):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("matplotlib chưa cài: pip install matplotlib")
        return ""

    os.makedirs(output_dir, exist_ok=True)
    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    n     = len(target_cols)
    ncols = 2
    nrows = (n + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes_flat = axes.flatten() if n > 1 else [axes]

    n_feat_str = f"{y_true.shape[1] if y_true.ndim > 1 else 1}-in"
    fig.suptitle(
        f"{title_prefix}Real vs Predict — Test Set (15%)\n"
        f"CNN 1D+LSTM | input → 7 output | {len(y_pred)} ngày",
        fontsize=12, fontweight='bold'
    )

    unit_map = {
        'temperature': '°C', 'precipitation': 'mm',
        'precipitation_probability': '%',
        'wind_speed': 'm/s', 'wind_direction': 'deg',
        'wind_gust': 'm/s', 'uv_index': ''
    }

    for i, col in enumerate(target_cols):
        if i >= len(axes_flat): break
        ax = axes_flat[i]
        yt = y_true[:, i] if y_true.ndim > 1 else y_true
        yp = y_pred[:, i] if y_pred.ndim > 1 else y_pred
        n_pts = min(len(yt), len(yp))

        if test_dates is not None and len(test_dates) >= n_pts:
            x_axis = pd.to_datetime(test_dates[:n_pts])
            ax.plot(x_axis, yt[:n_pts], color='#2980b9', lw=1.5, label='Real', marker='o', ms=2)
            ax.plot(x_axis, yp[:n_pts], color='#e74c3c', lw=1.8, label='Predict', marker='s', ms=2, ls='--')
            # Uncertainty band
            if y_std is not None:
                ys = y_std[:, i] if y_std.ndim > 1 else y_std
                ax.fill_between(x_axis,
                                yp[:n_pts] - 1.96 * ys[:n_pts],
                                yp[:n_pts] + 1.96 * ys[:n_pts],
                                alpha=0.2, color='#e74c3c', label='95% CI')
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
        else:
            ax.plot(yt[:n_pts], color='#2980b9', lw=1.5, label='Real')
            ax.plot(yp[:n_pts], color='#e74c3c', lw=1.8, label='Predict', ls='--')

        unit = unit_map.get(col, '')
        ax.set_title(f"{col} [{unit}]", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, f"real_vs_predict_{ts}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Biểu đồ lưu: {path}")
    return path


def plot_comparison(result, output_dir=PLOTS_DIR):
    if result.get('y_true') is None or len(result['y_true']) == 0:
        print("Không có test set để vẽ biểu đồ.")
        return
    return plot_predictions(
        y_true=result['y_true'], y_pred=result['y_pred'],
        target_cols=result['tgt_cols'],
        test_dates=result.get('test_dates'),
        output_dir=output_dir, title_prefix="CNN 1D+LSTM — ",
        y_std=result.get('y_std')
    )


# ─── MAIN TRAINING: 22 INPUT → 7 OUTPUT ──────────────────────────────────────

def train_multi_output(csv_path=CSV_PATH, quick=False, use_ensemble=True):
    """
    Train CNN 1D + LSTM: 22 biến input → 7 biến output.
      Output: temperature, precipitation, precipitation_probability,
              wind_speed, wind_direction, wind_gust, uv_index
    + Ensemble (LightGBM/GBR) nếu use_ensemble=True
    + Uncertainty (MC Dropout)
    Split: 70% train | 15% val | 15% test.
    """
    print("\n" + "=" * 70)
    print(f"TRAIN CNN 1D + LSTM v4 | {len(ALL_MODEL_FEATURES)} biến input → 7 output")
    print(f"  Dữ liệu   : {TRAIN_START} → {TRAIN_END}")
    print(f"  Split     : 70% train | 15% val | 15% test")
    print(f"  Ensemble  : {use_ensemble}")
    print(f"  Uncertainty: MC Dropout ({MC_SAMPLES} samples)")
    print("=" * 70)

    # 1. Load data
    df = load_model_data(csv_path)

    avail_feat = [c for c in ALL_MODEL_FEATURES if c in df.columns]
    avail_tgt  = [c for c in MODEL_TARGETS if c in df.columns]
    n_feat = len(avail_feat)
    n_tgt  = len(avail_tgt)
    print(f"\n  Input thực sự  ({n_feat}): {avail_feat}")
    print(f"  Output thực sự ({n_tgt}): {avail_tgt}")

    # 2. Làm sạch + split
    all_cols = list(dict.fromkeys(avail_feat + avail_tgt))
    print("\n  --- Làm sạch dữ liệu ---")
    df_train, df_val, df_test = _clean_train_val_test_split(
        df, cols=all_cols, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO,
        seq_len=SEQ_LEN, verbose=True
    )

    feat_train = df_train[avail_feat].values.astype(np.float32)
    tgt_train  = df_train[avail_tgt].values.astype(np.float32)
    feat_val   = df_val[avail_feat].values.astype(np.float32)
    tgt_val    = df_val[avail_tgt].values.astype(np.float32)
    feat_test  = df_test[avail_feat].values.astype(np.float32)
    tgt_test   = df_test[avail_tgt].values.astype(np.float32)

    # 3. Scale — fit trên TRAIN
    scaler_feat = MinMaxScaler()
    scaler_tgt  = MinMaxScaler()
    feat_tr_sc  = scaler_feat.fit_transform(feat_train)
    tgt_tr_sc   = scaler_tgt.fit_transform(tgt_train)
    feat_val_sc = scaler_feat.transform(feat_val)
    tgt_val_sc  = scaler_tgt.transform(tgt_val)
    feat_te_sc  = scaler_feat.transform(feat_test)
    tgt_te_sc   = scaler_tgt.transform(tgt_test)

    for arr in [feat_tr_sc, tgt_tr_sc, feat_val_sc, tgt_val_sc, feat_te_sc, tgt_te_sc]:
        np.nan_to_num(arr, nan=0.0, copy=False)

    # 4. Sequences
    X_train, y_train = create_multi_sequences(feat_tr_sc, tgt_tr_sc, SEQ_LEN)
    X_val,   y_val   = create_multi_sequences(feat_val_sc, tgt_val_sc, SEQ_LEN)
    X_test,  y_test  = create_multi_sequences(feat_te_sc, tgt_te_sc, SEQ_LEN)
    print(f"\n  Sequences: X_train={X_train.shape} | X_val={X_val.shape} | X_test={X_test.shape}")

    # 5. Build + train CNN-LSTM
    _lr     = 3e-4
    _epochs = 5  if quick else 300
    _batch  = 4  if quick else 32
    model = build_cnn_lstm_multi_model(SEQ_LEN, n_feat, n_tgt, lr=_lr)
    model.summary()

    cbs = [
        EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', patience=10, factor=0.5, min_lr=1e-6, verbose=1),
    ]
    print(f"\n  Training: {_epochs} epochs | batch={_batch} | lr={_lr}")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=_epochs, batch_size=_batch,
        callbacks=cbs, verbose=1
    )
    epochs_done = len(history.history['loss'])
    print(f"  Done: {epochs_done} epochs")

    # 6. Ensemble (nếu bật)
    ensemble_models = {}
    if use_ensemble and not quick:
        print("\n  --- Xây dựng Ensemble ---")
        ensemble_models = build_ensemble(
            X_train, scaler_tgt.inverse_transform(y_train),
            X_val,   scaler_tgt.inverse_transform(y_val),
            avail_tgt, avail_feat, verbose=True
        )

    # 7. Đánh giá trên Test set
    y_true_out = y_pred_out = y_std_out = None
    metrics_per_target = {}
    metrics_ensemble   = {}

    if len(X_test) > 0:
        # CNN-LSTM prediction (deterministic)
        y_pred_sc = model.predict(X_test, verbose=0)
        y_pred_out = scaler_tgt.inverse_transform(
            np.nan_to_num(y_pred_sc, nan=0.0, posinf=0.0, neginf=0.0))
        y_true_out = scaler_tgt.inverse_transform(
            np.nan_to_num(y_test, nan=0.0, posinf=0.0, neginf=0.0))
        np.nan_to_num(y_pred_out, nan=0.0, copy=False)
        np.nan_to_num(y_true_out, nan=0.0, copy=False)

        # MC Dropout uncertainty
        print("\n  Monte Carlo Dropout uncertainty...")
        y_mc_mean_sc, y_mc_std_sc = mc_dropout_predict(model, X_test, n_samples=MC_SAMPLES)
        y_pred_mc_out = scaler_tgt.inverse_transform(
            np.nan_to_num(y_mc_mean_sc, nan=0.0, posinf=0.0, neginf=0.0))
        # std (không inverse_transform tuyến tính, dùng scale factor)
        scale_range = scaler_tgt.data_max_ - scaler_tgt.data_min_
        scale_range[scale_range == 0] = 1.0
        y_std_out = y_mc_std_sc * scale_range

        # Ensemble prediction + blend
        if ensemble_models:
            ens_preds = ensemble_predict(ensemble_models, X_test, avail_tgt)
            y_pred_blended = blend_predictions(y_pred_out, ens_preds, avail_tgt, alpha=0.65)
        else:
            y_pred_blended = y_pred_out

        # Metrics NN
        print("\n  [CNN-LSTM Metrics]")
        metrics_per_target = evaluate_model(y_true_out, y_pred_out, avail_tgt, verbose=True)

        # Metrics blended
        if ensemble_models:
            print("\n  [Ensemble Blended Metrics]")
            metrics_ensemble = evaluate_model(y_true_out, y_pred_blended, avail_tgt, verbose=True)
            y_pred_out = y_pred_blended   # dùng blended làm kết quả cuối

        # Baseline so sánh
        if 'temp_baseline_clim' in df_test.columns and 'temperature' in avail_tgt:
            base_pred = df_test['temp_baseline_clim'].values[SEQ_LEN:]
            temp_true = y_true_out[:, avail_tgt.index('temperature')]
            n_min = min(len(base_pred), len(temp_true))
            if n_min > 0:
                mae_b  = float(mean_absolute_error(temp_true[:n_min], base_pred[:n_min]))
                rmse_b = float(np.sqrt(mean_squared_error(temp_true[:n_min], base_pred[:n_min])))
                print(f"\n  [Baseline Climatology] temperature: RMSE={rmse_b:.3f} | MAE={mae_b:.3f}")
    else:
        print("  Test set rỗng.")
        for col in avail_tgt:
            metrics_per_target[col] = {'rmse': 0.0, 'mae': 0.0, 'mape': None, 'r2': 0.0}

    # 8. Save
    model.save(os.path.join(MODEL_DIR, 'cnn_lstm_multi.keras'))
    joblib.dump(scaler_feat, os.path.join(MODEL_DIR, 'scaler_feat_multi.pkl'))
    joblib.dump(scaler_tgt,  os.path.join(MODEL_DIR, 'scaler_tgt_multi.pkl'))
    joblib.dump(avail_feat,  os.path.join(MODEL_DIR, 'feature_cols_multi.pkl'))
    joblib.dump(avail_tgt,   os.path.join(MODEL_DIR, 'target_cols_multi.pkl'))
    if ensemble_models:
        joblib.dump(ensemble_models, os.path.join(MODEL_DIR, 'ensemble_models.pkl'))

    test_dates = df_test['datetime'].values if 'datetime' in df_test.columns else None
    joblib.dump({
        'y_true': y_true_out, 'y_pred': y_pred_out,
        'y_std': y_std_out,
        'target_cols': avail_tgt,
        'test_dates': test_dates,
    }, os.path.join(MODEL_DIR, 'test_predictions.pkl'))

    results = {
        'model_type'         : f'CNN_1D_LSTM_{n_feat}in_7out_v4',
        'n_features'         : n_feat,
        'n_targets'          : n_tgt,
        'feature_cols'       : avail_feat,
        'target_cols'        : avail_tgt,
        'n_train_samples'    : len(X_train),
        'n_val_samples'      : len(X_val),
        'n_test_samples'     : len(X_test),
        'train_ratio'        : TRAIN_RATIO,
        'val_ratio'          : VAL_RATIO,
        'test_ratio'         : round(1 - TRAIN_RATIO - VAL_RATIO, 2),
        'data_range'         : f"{TRAIN_START} → {TRAIN_END}",
        'epochs_trained'     : epochs_done,
        'final_train_loss'   : float(history.history['loss'][-1]),
        'final_val_loss'     : float(history.history['val_loss'][-1]),
        'best_val_loss'      : float(min(history.history['val_loss'])),
        'training_date'      : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics_per_target' : metrics_per_target,
        'metrics_ensemble'   : metrics_ensemble,
        'ensemble_enabled'   : bool(ensemble_models),
        'uncertainty_mc_samples': MC_SAMPLES,
        'horizons'           : HORIZONS,
    }
    joblib.dump(results, os.path.join(MODEL_DIR, 'multi_results.pkl'))
    with open(os.path.join(MODEL_DIR, 'multi_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n  Saved: model/cnn_lstm_multi.keras ({n_feat} biến input)")
    print(f"  Saved: model/multi_results.json")
    if ensemble_models:
        print(f"  Saved: model/ensemble_models.pkl")

    return {
        'model': model, 'scaler_feat': scaler_feat, 'scaler_tgt': scaler_tgt,
        'feat_cols': avail_feat, 'tgt_cols': avail_tgt,
        'df': df, 'df_train': df_train, 'df_val': df_val, 'df_test': df_test,
        'split_idx': len(df_train),
        'y_true': y_true_out, 'y_pred': y_pred_out, 'y_std': y_std_out,
        'test_dates': test_dates,
        'results': results,
        'ensemble_models': ensemble_models,
    }


# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=f'Train CNN-LSTM v4 | {len(ALL_MODEL_FEATURES)} biến input → 7 output')
    parser.add_argument('--quick',        action='store_true', help='5 epochs')
    parser.add_argument('--plot',         action='store_true', help='Xuất biểu đồ')
    parser.add_argument('--no-ensemble',  action='store_true', help='Bỏ ensemble')
    parser.add_argument('--use-api',      action='store_true', help='Univariate từ API (cũ)')
    parser.add_argument('--lstm-only',    action='store_true', help='LSTM only (cũ)')
    parser.add_argument('--enriched',     action='store_true', help='(alias) same as default')
    args = parser.parse_args()

    print('=' * 70)
    print(f'TRAIN: CNN 1D + LSTM v4 | {len(ALL_MODEL_FEATURES)} biến input → 7 biến output')
    print(f'  Output: temperature, precipitation, precipitation_probability,')
    print(f'          wind_speed, wind_direction, wind_gust, uv_index')
    print(f'Dữ liệu: {CSV_PATH} | {TRAIN_START} → {TRAIN_END}')
    print(f'Split: 70% train | 15% val | 15% test')
    print(f'Ensemble: {not args.no_ensemble} | Uncertainty: MC Dropout ({MC_SAMPLES})')
    print('=' * 70)

    # Nhánh cũ: univariate
    if args.use_api or args.lstm_only:
        print("Chế độ univariate (cũ)...")
        data  = load_and_prepare_data(use_api=args.use_api)
        temps = data[FEATURE].values
        n_all = len(temps)
        idx_train = int(n_all * 0.70)
        idx_val   = int(n_all * 0.85)
        X_train_raw = temps[:idx_train]
        X_test_raw  = temps[idx_val:]
        X_train, y_train = create_sequences(X_train_raw)
        X_test,  y_test  = create_sequences(X_test_raw)
        scaler_X = MinMaxScaler(); scaler_y = MinMaxScaler()
        scaler_X.fit(X_train.reshape(-1, 1)); scaler_y.fit(y_train)
        X_tr_sc = scaler_X.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
        y_tr_sc = scaler_y.transform(y_train)
        X_te_sc = scaler_X.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)
        joblib.dump(scaler_X, f"{MODEL_DIR}/scaler_X_monthly.pkl")
        joblib.dump(scaler_y, f"{MODEL_DIR}/scaler_y_monthly.pkl")
        model = build_lstm_model() if args.lstm_only else build_cnn_lstm_model()
        cbs   = [EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
                 ReduceLROnPlateau(monitor='val_loss', patience=7, factor=0.5, min_lr=1e-6, verbose=1)]
        epochs, batch = (5, 4) if args.quick else (200, 16)
        history = model.fit(X_tr_sc, y_tr_sc, validation_split=0.15,
                            epochs=epochs, batch_size=batch, callbacks=cbs, verbose=1)
        mn = 'lstm_monthly_temp.keras' if args.lstm_only else 'cnn_lstm_monthly_temp.keras'
        model.save(f"{MODEL_DIR}/{mn}")
        y_pred = scaler_y.inverse_transform(model.predict(X_te_sc, verbose=0))
        mae  = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        try:    r2 = float(r2_score(y_test, y_pred))
        except: r2 = 0.0
        print(f"\nRMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}")
        res = {'rmse': rmse, 'mae': mae, 'r2': r2,
               'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        joblib.dump(res, f"{MODEL_DIR}/monthly_results.pkl")
        with open(f"{MODEL_DIR}/monthly_results.json", 'w') as f:
            json.dump(res, f, indent=2)
        exit(0)

    # Nhánh chính: multi-output với 22 biến
    result = train_multi_output(
        csv_path=CSV_PATH,
        quick=args.quick,
        use_ensemble=not args.no_ensemble
    )

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETED! | {result['results']['n_features']} input → 7 output | Split 70/15/15")
    print("=" * 70)
    print("\nMetrics Test Set (15%):")
    for col, m in result['results']['metrics_per_target'].items():
        mape_s = f"{m['mape']:.1f}%" if m.get('mape') is not None and not (isinstance(m['mape'], float) and np.isnan(m['mape'])) else "N/A"
        flag = '✅' if m['r2'] > 0 else '⚠️'
        print(f"  {col:<28}: RMSE={m['rmse']:.3f} | MAE={m['mae']:.3f} | MAPE={mape_s} | R2={m['r2']:.3f} {flag}")

    if result['results'].get('ensemble_enabled'):
        print("\nEnsemble Blended Metrics:")
        for col, m in result['results'].get('metrics_ensemble', {}).items():
            mape_s = f"{m['mape']:.1f}%" if m.get('mape') is not None and not (isinstance(m['mape'], float) and np.isnan(m['mape'])) else "N/A"
            print(f"  {col:<28}: RMSE={m['rmse']:.3f} | MAE={m['mae']:.3f} | MAPE={mape_s} | R2={m['r2']:.3f}")

    if args.plot and result.get('y_true') is not None:
        print("\nVẽ biểu đồ Real vs Predict...")
        plot_comparison(result)

    print("\nBước tiếp theo:")
    print("  python forecast_next_month.py      # Dự báo tối đa 90 ngày sau CSV")
    print("  python predict_future_today.py     # Dự báo từ hôm nay (tối đa 90 ngày)")
    print('=' * 70)