"""
predict_future_today.py — Dự báo TƯƠNG LAI từ hôm nay (tối đa 90 ngày)
⚠️  FILE NÀY CHỈ DÀNH CHO DỰ BÁO TƯƠNG LAI — KHÔNG DÙNG CHUNG VỚI forecast_next_month.py

Quy trình:
  1. Load CSV 2015-2025 (oiko_hue_2015_2025.csv)
  2. Kéo thêm dữ liệu API THẬT từ sau CSV đến ngày hiện tại (live data)
  3. Kết hợp CSV + live → seed data đầy đủ 22 biến + features mới
  4. Lưu vào data/live_training_data.csv (KHÔNG ghi đè CSV gốc)
  5. Train CNN 1D + LSTM (22 input → 6 output), 70%/15%/15%
     + Ensemble (LightGBM/GBR nếu có)
  6. Dự báo recursive 1–90 ngày tương lai BẮT ĐẦU TỪ NGÀY MAI (today+1)
  7. Uncertainty via MC Dropout
  8. Xuất kết quả + biểu đồ (prefix: future_forecast_)

FIX:
  - Đảm bảo dự báo bắt đầu đúng từ today+1 (ngày bấm nút)
  - Input/Output features nhất quán với CSV model (22 biến input, 6 biến output)
  - fetch_and_combine_live_data fetch đủ đến ngày hôm nay thực tế

Usage:
    python predict_future_today.py              # Dự báo 30 ngày
    python predict_future_today.py --days 90    # Dự báo 90 ngày (tối đa)
    python predict_future_today.py --quick      # 5 epochs (test nhanh)
    python predict_future_today.py --no-retrain # Dùng model live đã có
    python predict_future_today.py --no-mc      # Bỏ MC Dropout
    python predict_future_today.py --no-plot    # Không vẽ biểu đồ
"""

import os
import json
import joblib
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ─── IMPORT FEATURE PIPELINE ─────────────────────────────────────────────────
try:
    from feature_pipeline import build_features as _fp_build, load_feature_cols as _fp_load
    _FP_AVAILABLE = True
except ImportError:
    _FP_AVAILABLE = False

# ─── CONFIG ──────────────────────────────────────────────────────────────────
LAT, LON       = 16.4697, 107.5859
_BD            = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(_BD, "model")
OUTPUT_DIR     = os.path.join(_BD, "outputs")
PLOTS_DIR      = os.path.join(_BD, "outputs", "plots")
CSV_PATH       = os.path.join(_BD, 'data', 'oiko_hue_2015_2025.csv')
LIVE_TRAIN_CSV = os.path.join(_BD, "data", "live_training_data.csv")
SEQ_LEN        = 30
MAX_DAYS       = 90
MC_SAMPLES     = 20

for d in [MODEL_DIR, OUTPUT_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── FEATURES & TARGETS — nhất quán với train_monthly.py ────────────────────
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
# Tổng 22 biến input — GIỐNG HOÀN TOÀN với train_monthly.py
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES

# 6 biến output — GIỐNG HOÀN TOÀN với train_monthly.py
MODEL_TARGETS = [
    'temperature', 'precipitation',
    'wind_speed', 'wind_direction', 'wind_gust', 'uv_index',
]

# Physical bounds đầy đủ 22 biến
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


def _calc_precip_prob_scalar(rain: float, rh: float = 75.0) -> float:
    """
    Tính xác suất mưa (%) từ lượng mưa và độ ẩm — scalar, dùng trong forecast loop.
    Fallback khi model cũ (6 output) không có precipitation_probability trong tgt_cols.
    """
    if rain > 0:
        hours_est = min(rain * 0.8, 24.0)
        ph  = min(hours_est / 24.0 * 100.0, 100.0)
        pp  = min(rain / 10.0 * 40.0 + 50.0, 95.0)
        return round(max(5.0, ph * 0.5 + pp * 0.5), 1)
    else:
        return round(max(5.0, min(rh / 100.0 * 20.0, 20.0)), 1)


# ─── DATA CLEANING ───────────────────────────────────────────────────────────

def _fill_nan_series(s):
    s = pd.to_numeric(s, errors='coerce')
    s = s.interpolate(method='linear', limit_direction='both').ffill().bfill()
    if s.isna().any():
        med = s.median()
        s = s.fillna(med if pd.notna(med) else 0.0)
    return s


def _fix_datetime(df):
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df = df.dropna(subset=['datetime']).reset_index(drop=True)
    return df


def _add_all_features(df):
    """Thêm đầy đủ features mới cho combined data (CSV + live)."""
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

    if 'pressure' in df.columns:
        df['pressure_change_1d'] = df['pressure'].diff(1)
        df['pressure_change_3d'] = df['pressure'].diff(3)
        df['pressure_change_7d'] = df['pressure'].diff(7)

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

    df['_md_key'] = df['datetime'].dt.strftime('%m-%d')
    if 'temperature' in df.columns:
        df['temp_baseline_clim'] = df.groupby('_md_key')['temperature'].transform('mean').round(3)
    if 'precipitation' in df.columns:
        df['precip_baseline_clim'] = df.groupby('_md_key')['precipitation'].transform('mean').round(3)
    df = df.drop(columns=['_md_key'], errors='ignore')

    return df


def _clean_dataframe(df, cols, apply_iqr_cap=True, verbose=True):
    df = _fix_datetime(df)
    df = df.copy()
    for col in cols:
        if col in df.columns and df[col].isna().any():
            df[col] = _fill_nan_series(df[col])
    for col, (lo, hi) in _PHYSICAL_BOUNDS.items():
        if col in df.columns:
            n = ((df[col] < lo) | (df[col] > hi)).sum()
            if n > 0 and verbose:
                print(f"  [clip] {col}: {n} giá trị ngoài [{lo},{hi}]")
            df[col] = df[col].clip(lower=lo, upper=hi)
    if apply_iqr_cap:
        no_cap = {'wind_direction', 'precipitation'}
        for col in cols:
            if col not in df.columns or col in no_cap:
                continue
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0: continue
            lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
            n = ((df[col] < lo) | (df[col] > hi)).sum()
            if n > 0 and verbose:
                print(f"  [iqr]  {col}: {n} outlier → clip [{lo:.2f},{hi:.2f}]")
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def _clean_train_val_test_split(df, cols, train_ratio=0.70, val_ratio=0.15,
                                  seq_len=30, verbose=True):
    df = _fix_datetime(df)
    df = df.sort_values('datetime').reset_index(drop=True)
    df = _add_all_features(df)
    for col in cols:
        if col in df.columns and df[col].isna().any():
            df[col] = _fill_nan_series(df[col])
    for col, (lo, hi) in _PHYSICAL_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)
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
    no_cap = {'wind_direction', 'precipitation'}
    for col in cols:
        if col not in df_train.columns or col in no_cap:
            continue
        q1, q3 = df_train[col].quantile(0.25), df_train[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0: continue
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        for dset in [df_train, df_val, df_test]:
            dset[col] = dset[col].clip(lower=lo, upper=hi)
    return df_train, df_val, df_test


def _clean_seed_for_inference(df, feat_cols, seq_len=30):
    df = _fix_datetime(df)
    df = df.copy()
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].isna().any():
            df[col] = _fill_nan_series(df[col])
    for col in feat_cols:
        if col in _PHYSICAL_BOUNDS and col in df.columns:
            lo, hi = _PHYSICAL_BOUNDS[col]
            df[col] = df[col].clip(lower=lo, upper=hi)
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


# ─── STEP 1: FETCH LIVE DATA (CSV + API) ─────────────────────────────────────

def fetch_and_combine_live_data(days_back: int = 540) -> tuple:
    """
    Pipeline RIÊNG cho Future Forecast:
    1. Load CSV 2015-2025 làm nền tảng
    2. Kéo API THẬT từ SAU CSV đến TODAY (không phải chỉ đến live_end)
    3. Kết hợp → seed data đầy đủ 22 biến + features
    4. Lưu vào live_training_data.csv (KHÔNG ghi đè CSV gốc)

    FIX: fetch đến today (không trừ 5 ngày) để seed data luôn có
         dữ liệu sát ngày hôm nay nhất có thể. Archive API giới hạn
         đến today-5, nhưng forecast API bù gap 5 ngày gần nhất.
    """
    from weather_api import fetch_enriched_live, OpenMeteoError

    today = datetime.now().date()
    print(f"\n📂 [Future Forecast] Load CSV gốc: {CSV_PATH}")

    # Load CSV gốc
    df_csv = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    if 'datetime (UTC)' in df_csv.columns:
        df_csv['datetime'] = pd.to_datetime(df_csv['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df_csv.columns:
        df_csv['datetime'] = pd.to_datetime(df_csv['datetime'], errors='coerce')

    drop_cols = ['weather_icon', 'weather_condition',
                 'precipitation_accumulated', 'weather_code']
    df_csv = df_csv.drop(columns=[c for c in drop_cols if c in df_csv.columns], errors='ignore')
    df_csv = df_csv.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
    csv_end = df_csv['datetime'].max()
    print(f"   CSV: {len(df_csv):,} ngày | {df_csv['datetime'].min().date()} → {csv_end.date()}")

    # FIX: Tính days_back đủ để cover từ CSV đến hôm nay
    gap_days = (today - csv_end.date()).days
    effective_days_back = max(days_back, gap_days + 60)  # thêm 60 ngày buffer
    print(f"\n🌐 Kéo live API: fetch_enriched_live(days_back={effective_days_back})...")
    print(f"   Mục tiêu: data đến gần {today} nhất có thể")

    df_live_new = pd.DataFrame()
    try:
        # fetch_enriched_live tự kết hợp Archive + Forecast API
        # → tự bù gap 5 ngày cuối bằng Forecast API
        df_live_full = fetch_enriched_live(LAT, LON, days_back=effective_days_back)
        df_live_full = _fix_datetime(df_live_full)

        # Chỉ lấy phần MỚI hơn CSV
        df_live_new = df_live_full[
            df_live_full['datetime'] > csv_end
        ].copy()

        if len(df_live_new) > 0:
            live_latest = df_live_new['datetime'].max().date()
            print(f"   ✅ Live API mới: {len(df_live_new)} ngày "
                  f"({df_live_new['datetime'].min().date()} → {live_latest})")
            if live_latest < today - timedelta(days=5):
                print(f"   ⚠️  Dữ liệu mới nhất chỉ đến {live_latest} "
                      f"(thiếu {(today - live_latest).days} ngày — giới hạn Archive API)")
        else:
            print(f"   ℹ️  CSV đã cập nhật đến {csv_end.date()}, không có data mới")
    except OpenMeteoError as e:
        print(f"   ⚠️ Live API failed: {e} → chỉ dùng CSV")

    # Kết hợp CSV + live
    if len(df_live_new) > 0:
        df_combined = pd.concat([df_csv, df_live_new], ignore_index=True)
        df_combined = (df_combined.drop_duplicates(subset='datetime')
                       .sort_values('datetime').reset_index(drop=True))
    else:
        df_combined = df_csv.copy()

    actual_latest = df_combined['datetime'].max().date()
    print(f"\n📊 Combined: {len(df_combined):,} ngày | "
          f"{df_combined['datetime'].min().date()} → {actual_latest}")
    print(f"   Dự báo sẽ bắt đầu từ: {actual_latest + timedelta(days=1)} → {today + timedelta(days=1)}")

    # Thêm features
    print("\n  Thêm features (time/pressure_change/lag/roll/baseline)...")
    df_combined = _add_all_features(df_combined)

    # Xác định feat_cols — ưu tiên dùng đầy đủ 22 biến như CSV model
    avail_new = [c for c in NEW_FEATURES if c in df_combined.columns]
    if len(avail_new) >= 5:
        use_features = ALL_FEATURES
        print(f"  ✅ Dùng 22 biến input ({len(avail_new)}/11 biến mới có sẵn) — khớp với CSV model")
    else:
        use_features = BASE_FEATURES
        print(f"  ⚠️ Chỉ {len(avail_new)} biến mới → dùng 10 biến gốc "
              f"(chạy data_merge_api.py để có đủ 22 biến)")

    df_combined = _clean_dataframe(df_combined, cols=use_features,
                                    apply_iqr_cap=True, verbose=True)

    # Tích hợp pipeline features (nếu có)
    if _FP_AVAILABLE:
        try:
            _df_pipe, _pipe_cols = _fp_build(df_combined.copy(), mode='inference')
            _new_cols = [c for c in _pipe_cols if c not in df_combined.columns]
            if _new_cols:
                _df_pipe_reset = _df_pipe.reset_index()
                if 'index' in _df_pipe_reset.columns:
                    _df_pipe_reset = _df_pipe_reset.rename(columns={'index': 'datetime'})
                _df_pipe_reset['datetime'] = pd.to_datetime(_df_pipe_reset['datetime'], errors='coerce')
                df_combined['datetime'] = pd.to_datetime(df_combined['datetime'], errors='coerce')
                df_combined = df_combined.merge(
                    _df_pipe_reset[['datetime'] + _new_cols],
                    on='datetime', how='left', suffixes=('', '_pipe')
                )
                print(f"   [feature_pipeline] Thêm {len(_new_cols)} pipeline features")
        except Exception as _e:
            print(f"   [feature_pipeline] WARN: {_e}")

    # Lưu live CSV
    df_combined.to_csv(LIVE_TRAIN_CSV, index=False, encoding='utf-8-sig')
    print(f"\n💾 Đã lưu live data: {LIVE_TRAIN_CSV} ({len(df_combined):,} ngày)")
    print(f"   ⚠️  CSV gốc {CSV_PATH} KHÔNG bị thay đổi")

    return df_combined, use_features


# ─── STEP 2: TRAIN LIVE MODEL ────────────────────────────────────────────────

def train_live_model(df: pd.DataFrame, use_features: list,
                     quick: bool = False, use_ensemble: bool = True) -> dict:
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from train_monthly import (build_cnn_lstm_multi_model, create_multi_sequences,
                                evaluate_model, _try_build_lgbm_ensemble,
                                blend_predictions)

    n_feat = len(use_features)
    print("\n" + "=" * 60)
    print(f"TRAIN CNN 1D + LSTM LIVE v4 | {n_feat} input → 6 output")
    print(f"  Input features ({n_feat}): {use_features}")
    print(f"  Output targets (6): {MODEL_TARGETS}")
    print(f"  Dữ liệu: {df['datetime'].min().date()} → {df['datetime'].max().date()}")
    print(f"  Split  : 70% train / 15% val / 15% test")
    print(f"  Ensemble: {use_ensemble}")
    print("=" * 60)

    feat_cols = [c for c in use_features if c in df.columns]
    tgt_cols  = [c for c in MODEL_TARGETS if c in df.columns]

    # Đảm bảo đủ targets
    missing_tgt = [c for c in MODEL_TARGETS if c not in df.columns]
    if missing_tgt:
        print(f"  ⚠️ Thiếu target cols: {missing_tgt} → thêm giá trị 0")
        for c in missing_tgt:
            df[c] = 0.0
        tgt_cols = MODEL_TARGETS

    all_cols = list(dict.fromkeys(feat_cols + tgt_cols))

    df_train, df_val, df_test = _clean_train_val_test_split(
        df, cols=all_cols, train_ratio=0.70, val_ratio=0.15,
        seq_len=SEQ_LEN, verbose=True
    )

    feat_train = df_train[feat_cols].values.astype(np.float32)
    tgt_train  = df_train[tgt_cols].values.astype(np.float32)
    feat_val   = df_val[feat_cols].values.astype(np.float32)
    tgt_val    = df_val[tgt_cols].values.astype(np.float32)
    feat_test  = df_test[feat_cols].values.astype(np.float32)
    tgt_test   = df_test[tgt_cols].values.astype(np.float32)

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

    X_train, y_train = create_multi_sequences(feat_tr_sc, tgt_tr_sc, SEQ_LEN)
    X_val,   y_val   = create_multi_sequences(feat_val_sc, tgt_val_sc, SEQ_LEN)
    X_test,  y_test  = create_multi_sequences(feat_te_sc, tgt_te_sc, SEQ_LEN)
    print(f"  Sequences: X_train={X_train.shape} | X_val={X_val.shape} | X_test={X_test.shape}")

    _lr     = 3e-4
    _epochs = 5  if quick else 150
    _batch  = 4  if quick else 32
    model = build_cnn_lstm_multi_model(
        seq_len=SEQ_LEN, n_features=len(feat_cols),
        n_outputs=len(tgt_cols), lr=_lr
    )
    cbs = [
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', patience=8, factor=0.5, min_lr=1e-6, verbose=1),
    ]
    print(f"\n  Training: {_epochs} epochs | batch={_batch} | lr={_lr}")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=_epochs, batch_size=_batch, callbacks=cbs, verbose=1
    )
    epochs_done = len(history.history['loss'])
    print(f"  Done: {epochs_done} epochs")

    # Ensemble
    ensemble_models = {}
    if use_ensemble and not quick:
        print("\n  Xây dựng Ensemble...")
        for i, col in enumerate(tgt_cols):
            X_flat_tr = X_train.mean(axis=1)
            X_flat_v  = X_val.mean(axis=1)
            yt_tr = scaler_tgt.inverse_transform(y_train)[:, i]
            yt_v  = scaler_tgt.inverse_transform(y_val)[:, i]
            m, mtype = _try_build_lgbm_ensemble(X_flat_tr, yt_tr, X_flat_v, yt_v)
            if m is not None:
                ensemble_models[col] = {'model': m, 'type': mtype}
                print(f"    [{mtype}] {col} ✅")

    # Đánh giá Test set
    metrics = {}
    if len(X_test) > 0:
        y_pred_sc  = model.predict(X_test, verbose=0)
        y_pred_out = scaler_tgt.inverse_transform(
            np.nan_to_num(y_pred_sc, nan=0.0, posinf=0.0, neginf=0.0))
        y_true_out = scaler_tgt.inverse_transform(
            np.nan_to_num(y_test, nan=0.0, posinf=0.0, neginf=0.0))

        if ensemble_models:
            ens_preds = {}
            X_flat_te = X_test.mean(axis=1)
            for col in tgt_cols:
                if col in ensemble_models:
                    try:
                        ens_preds[col] = ensemble_models[col]['model'].predict(X_flat_te)
                    except Exception:
                        pass
            y_pred_out = blend_predictions(y_pred_out, ens_preds, tgt_cols, alpha=0.65)

        metrics = evaluate_model(y_true_out, y_pred_out, tgt_cols, verbose=True)

        if 'temp_baseline_clim' in df_test.columns and 'temperature' in tgt_cols:
            base = df_test['temp_baseline_clim'].values[SEQ_LEN:]
            temp_true = y_true_out[:, tgt_cols.index('temperature')]
            n_min = min(len(base), len(temp_true))
            if n_min > 0:
                from sklearn.metrics import mean_absolute_error, mean_squared_error
                mae_b  = float(mean_absolute_error(temp_true[:n_min], base[:n_min]))
                rmse_b = float(np.sqrt(mean_squared_error(temp_true[:n_min], base[:n_min])))
                print(f"\n  [Baseline Climatology] temperature: RMSE={rmse_b:.3f} | MAE={mae_b:.3f}")

    # Save
    model.save(os.path.join(MODEL_DIR, 'cnn_lstm_live_multi.keras'))
    joblib.dump(scaler_feat, os.path.join(MODEL_DIR, 'scaler_feat_live_multi.pkl'))
    joblib.dump(scaler_tgt,  os.path.join(MODEL_DIR, 'scaler_tgt_live_multi.pkl'))
    joblib.dump(feat_cols,   os.path.join(MODEL_DIR, 'feat_cols_live_multi.pkl'))
    joblib.dump(tgt_cols,    os.path.join(MODEL_DIR, 'tgt_cols_live_multi.pkl'))
    if ensemble_models:
        joblib.dump(ensemble_models, os.path.join(MODEL_DIR, 'ensemble_live_models.pkl'))

    res = {
        'model_type'    : f'CNN_1D_LSTM_Live_{n_feat}in_6out_v4',
        'n_features'    : n_feat,
        'n_targets'     : len(tgt_cols),
        'feature_cols'  : feat_cols,
        'target_cols'   : tgt_cols,
        'epochs_trained': epochs_done,
        'train_days'    : len(df_train),
        'val_days'      : len(df_val),
        'test_days'     : len(df_test),
        'split'         : '70% train / 15% val / 15% test',
        'training_date' : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'data_range'    : f"{df['datetime'].min().date()} → {df['datetime'].max().date()}",
        'metrics'       : metrics,
        'ensemble'      : bool(ensemble_models),
        'pipeline'      : 'future_forecast',
        'note'          : f'Live model — CSV(2015-2025)+API → {n_feat} biến input, 6 biến output',
    }
    with open(os.path.join(MODEL_DIR, 'live_multi_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n  ✅ Saved: model/cnn_lstm_live_multi.keras ({n_feat} biến input, 6 biến output)")
    if ensemble_models:
        print(f"  ✅ Saved: model/ensemble_live_models.pkl")

    return {
        'model': model, 'scaler_feat': scaler_feat, 'scaler_tgt': scaler_tgt,
        'feat_cols': feat_cols, 'tgt_cols': tgt_cols, 'df': df,
        'ensemble_models': ensemble_models,
    }


def load_existing_live_model() -> dict:
    """Load model live đã train trước đó."""
    from tensorflow.keras.models import load_model as _lm
    for prefix, fc, tc, sf, st in [
        ('cnn_lstm_live_multi', 'feat_cols_live_multi', 'tgt_cols_live_multi',
         'scaler_feat_live_multi', 'scaler_tgt_live_multi'),
        ('cnn_lstm_multi', 'feature_cols_multi', 'target_cols_multi',
         'scaler_feat_multi', 'scaler_tgt_multi'),
    ]:
        mp = os.path.join(MODEL_DIR, f'{prefix}.keras')
        if os.path.exists(mp):
            print(f"Load model: {mp}")
            model       = _lm(mp, compile=False)
            scaler_feat = joblib.load(os.path.join(MODEL_DIR, f'{sf}.pkl'))
            scaler_tgt  = joblib.load(os.path.join(MODEL_DIR, f'{st}.pkl'))
            feat_cols   = joblib.load(os.path.join(MODEL_DIR, f'{fc}.pkl'))
            tgt_cols    = joblib.load(os.path.join(MODEL_DIR, f'{tc}.pkl'))
            ensemble_models = {}
            for ep in ['ensemble_live_models.pkl', 'ensemble_models.pkl']:
                ep_path = os.path.join(MODEL_DIR, ep)
                if os.path.exists(ep_path):
                    ensemble_models = joblib.load(ep_path)
                    break
            return {
                'model': model, 'scaler_feat': scaler_feat, 'scaler_tgt': scaler_tgt,
                'feat_cols': feat_cols, 'tgt_cols': tgt_cols,
                'ensemble_models': ensemble_models,
            }
    raise FileNotFoundError(
        "Không tìm thấy model live!\n"
        "Chạy: python predict_future_today.py (bỏ --no-retrain)"
    )


# ─── STEP 3: FORECAST FUTURE — BẮT ĐẦU ĐÚNG TỪ TODAY+1 ─────────────────────

def predict_future(artifacts: dict, seed_df: pd.DataFrame, n_days: int,
                   use_mc: bool = True) -> pd.DataFrame:
    """
    Recursive forecast cho pipeline future.

    FIX QUAN TRỌNG:
    - Dự báo luôn bắt đầu từ TODAY+1 (ngày bấm nút), không phụ thuộc
      vào ngày cuối của seed_df.
    - Nếu seed_df kết thúc trước today, dùng last SEQ_LEN rows làm seed
      nhưng gán ngày dự báo = today+1, today+2, ...
    """
    model       = artifacts['model']
    scaler_feat = artifacts['scaler_feat']
    scaler_tgt  = artifacts['scaler_tgt']
    feat_cols   = artifacts['feat_cols']
    tgt_cols    = artifacts['tgt_cols']
    ensemble_models = artifacts.get('ensemble_models', {})

    # FIX: ngày dự báo BẮT ĐẦU từ TODAY+1 (không phụ thuộc seed_df)
    today = datetime.now().date()
    forecast_start = today + timedelta(days=1)

    seed_df  = _clean_seed_for_inference(seed_df, feat_cols=feat_cols, seq_len=SEQ_LEN)
    seed_feat    = seed_df[feat_cols].values[-SEQ_LEN:].astype(np.float32)
    np.nan_to_num(seed_feat, nan=0.0, copy=False)
    seed_feat_sc = scaler_feat.transform(seed_feat)
    history_sc   = list(seed_feat_sc)
    predictions  = []
    predictions_std = []

    scale_range = scaler_tgt.data_max_ - scaler_tgt.data_min_
    scale_range[scale_range == 0] = 1.0

    seed_latest = pd.to_datetime(seed_df['datetime'].iloc[-1]).date() if 'datetime' in seed_df.columns else 'N/A'
    print(f"🔮 [Future Forecast] Seed data đến: {seed_latest}")
    print(f"   Dự báo {n_days} ngày: {forecast_start} → {today + timedelta(days=n_days)}")
    print(f"   Input: {len(feat_cols)} biến, Output: {len(tgt_cols)} biến")

    for _ in range(n_days):
        arr = np.array(history_sc[-SEQ_LEN:]).reshape(1, SEQ_LEN, len(feat_cols))

        if use_mc:
            mc_preds = []
            for _ in range(MC_SAMPLES):
                p = model(arr, training=True).numpy()
                mc_preds.append(p)
            mc_preds = np.array(mc_preds)
            pred_sc_mean = mc_preds.mean(axis=0)
            pred_sc_std  = mc_preds.std(axis=0)
            pred = scaler_tgt.inverse_transform(
                np.nan_to_num(pred_sc_mean, nan=0.0, posinf=0.0, neginf=0.0))
            std_real = pred_sc_std[0] * scale_range
        else:
            pred_sc = model.predict(arr, verbose=0)
            pred = scaler_tgt.inverse_transform(
                np.nan_to_num(pred_sc, nan=0.0, posinf=0.0, neginf=0.0))
            std_real = np.zeros(len(tgt_cols))

        row = dict(zip(tgt_cols, pred[0].tolist()))
        std_row = {f'{c}_std': float(std_real[i]) for i, c in enumerate(tgt_cols)}

        if ensemble_models:
            X_flat = arr.mean(axis=1)
            for i, col in enumerate(tgt_cols):
                if col in ensemble_models:
                    try:
                        e_pred = float(ensemble_models[col]['model'].predict(X_flat)[0])
                        row[col] = 0.65 * row[col] + 0.35 * e_pred
                    except Exception:
                        pass

        # Physical clamp
        row['temperature']   = max(5.0, min(45.0,  row.get('temperature', 25)))
        row['precipitation'] = max(0.0,             row.get('precipitation', 0))
        row['wind_speed']    = max(0.0,             row.get('wind_speed', 0))
        row['wind_gust']     = max(row.get('wind_speed', 0), row.get('wind_gust', 0))
        row['uv_index']      = max(0.0, min(15.0,  row.get('uv_index', 0)))

        # Tính / clamp precipitation_probability
        # Ưu tiên: (1) model 7-output đã dự báo → clamp 0–100
        #          (2) fallback: tính từ precipitation + relative_humidity của seed
        if 'precipitation_probability' in row and row['precipitation_probability'] > 0:
            row['precipitation_probability'] = max(0.0, min(100.0,
                row['precipitation_probability']))
        else:
            rh_now = float(seed_df['relative_humidity'].iloc[-1]) \
                     if 'relative_humidity' in seed_df.columns else 75.0
            row['precipitation_probability'] = _calc_precip_prob_scalar(
                row['precipitation'], rh_now)

        predictions.append(row)
        predictions_std.append(std_row)

        next_feat = np.array([
            row.get(c, seed_feat[-1, i]) for i, c in enumerate(feat_cols)
        ]).reshape(1, -1)
        history_sc.append(scaler_feat.transform(next_feat)[0])

    # FIX: gán đúng ngày bắt đầu từ TODAY+1
    dates  = [forecast_start + timedelta(days=i) for i in range(n_days)]
    df_out = pd.DataFrame(predictions)
    df_std = pd.DataFrame(predictions_std)
    df_out = pd.concat([df_out, df_std], axis=1)
    df_out.insert(0, 'datetime', pd.to_datetime([d for d in dates]))

    if 'precipitation' in df_out.columns:
        df_out['precipitation_accumulated'] = df_out['precipitation'].cumsum().round(2)
    df_out['forecast_day'] = range(1, n_days + 1)

    return df_out


# ─── STEP 4: PRINT + SAVE ────────────────────────────────────────────────────

def print_forecast(df_pred: pd.DataFrame):
    dirs = ["Bắc","BĐB","ĐĐB","Đông","ĐĐN","NĐN","Nam","NTN",
            "TTN","Tây","TTB","BTB","Bắc","BĐB","ĐĐB","Đông"]
    today = datetime.now().date()
    print("\n" + "=" * 70)
    print(f"DỰ BÁO THỜI TIẾT HUẾ — {len(df_pred)} NGÀY TỪ {today + timedelta(days=1)}")
    print("=" * 70)
    for _, row in df_pred.iterrows():
        d = str(row['datetime'].date() if hasattr(row['datetime'], 'date') else row['datetime'])[:10]
        temp_std = row.get('temperature_std', None)
        std_str = f" ±{temp_std:.1f}" if (temp_std is not None and temp_std > 0) else ""
        print(f"\n  {d}")
        if 'temperature' in row:
            print(f"    Nhiệt độ  : {row['temperature']:.1f}°C{std_str}")
        if 'precipitation' in row:
            pp = row.get('precipitation_probability', 0) or 0
            print(f"    Mưa       : {row['precipitation']:.1f} mm  (XS {pp:.0f}%)")
        if 'wind_speed' in row:
            wd = row.get('wind_direction', 0) or 0
            wg = row.get('wind_gust', row['wind_speed']) or row['wind_speed']
            ds = dirs[int((float(wd) + 11.25) / 22.5) % 16]
            print(f"    Gió       : {row['wind_speed']:.1f} m/s {ds}  (giật {wg:.1f} m/s)")
        if 'uv_index' in row:
            print(f"    UV index  : {row['uv_index']:.1f}")
        print("  " + "-" * 50)
    if 'temperature' in df_pred:
        print(f"\n  Nhiệt độ: TB={df_pred['temperature'].mean():.1f}°C | "
              f"Min={df_pred['temperature'].min():.1f} | Max={df_pred['temperature'].max():.1f}")
    if 'precipitation' in df_pred:
        print(f"  Tổng mưa: {df_pred['precipitation'].sum():.1f} mm")


def save_forecast(df_pred: pd.DataFrame) -> str:
    ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(OUTPUT_DIR, f"future_forecast_{ts}.csv")
    df_pred.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"💾 CSV: {csv_path}")

    today = datetime.now().date()
    summary = {
        'generated_at'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'forecast_days'  : len(df_pred),
        'forecast_from'  : str(today + timedelta(days=1)),
        'start_date'     : str(df_pred['datetime'].iloc[0])[:10],
        'end_date'       : str(df_pred['datetime'].iloc[-1])[:10],
        'model'          : 'CNN_1D_LSTM_Live_v4',
        'pipeline'       : 'future_forecast',
        'has_uncertainty': 'temperature_std' in df_pred.columns,
        'note'           : f'Future forecast từ {today + timedelta(days=1)} — CSV(2015-2025)+live API',
        'statistics': {
            'temperature': {
                'mean': round(float(df_pred['temperature'].mean()), 2),
                'min' : round(float(df_pred['temperature'].min()),  2),
                'max' : round(float(df_pred['temperature'].max()),  2),
            } if 'temperature' in df_pred else {},
            'total_precipitation': round(float(df_pred['precipitation'].sum()), 2)
                                   if 'precipitation' in df_pred else 0,
        }
    }
    json_path = os.path.join(OUTPUT_DIR, f"future_forecast_{ts}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"💾 JSON: {json_path}")
    return csv_path


# ─── STEP 5: PLOT ─────────────────────────────────────────────────────────────

def plot_future(df_pred: pd.DataFrame, tgt_cols: list):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("matplotlib chưa cài"); return

    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    n     = len(tgt_cols)
    ncols = 2
    nrows = (n + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    start_str = str(df_pred['datetime'].iloc[0])[:10]
    end_str   = str(df_pred['datetime'].iloc[-1])[:10]
    today_str = str(datetime.now().date())
    title = (f"Dự báo Thời tiết Huế TƯƠNG LAI — {len(df_pred)} ngày\n"
             f"CNN 1D+LSTM | CSV(2015-2025) + Live API | Tạo lúc: {today_str}\n"
             f"({start_str} → {end_str})")
    fig.suptitle(title, fontsize=11, fontweight='bold')

    unit_map = {'temperature': '°C', 'precipitation': 'mm',
                'wind_speed': 'm/s', 'wind_direction': '°',
                'wind_gust': 'm/s', 'uv_index': ''}
    dates = pd.to_datetime(df_pred['datetime'])

    for i, col in enumerate(tgt_cols):
        if i >= len(axes_flat): break
        ax = axes_flat[i]
        if col in df_pred.columns:
            yp = df_pred[col].values
            if col == 'precipitation':
                ax.bar(dates, yp, color='#3498db', alpha=0.75, width=0.6, label='Dự báo AI')
            else:
                ax.plot(dates, yp, color='#e74c3c', lw=2, marker='o', ms=4, label='Dự báo AI')
            std_col = f'{col}_std'
            if std_col in df_pred.columns:
                std_v = df_pred[std_col].values
                ax.fill_between(dates, yp - 1.96*std_v, yp + 1.96*std_v,
                                alpha=0.2, color='#e74c3c', label='95% CI')

        unit = unit_map.get(col, '')
        ax.set_title(f"{col} [{unit}]", fontsize=10, fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(dates) // 10)))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"future_{ts}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Biểu đồ: {path}")
    return path


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Dự báo TƯƠNG LAI từ hôm nay — tối đa 90 ngày'
    )
    parser.add_argument('--days',        type=int, default=30,
                        help=f'Số ngày dự báo (1-{MAX_DAYS}, mặc định 30)')
    parser.add_argument('--days-back',   type=int, default=540)
    parser.add_argument('--quick',       action='store_true')
    parser.add_argument('--no-retrain',  action='store_true')
    parser.add_argument('--no-ensemble', action='store_true')
    parser.add_argument('--no-mc',       action='store_true')
    parser.add_argument('--no-plot',     action='store_true')
    parser.add_argument('--multi',       action='store_true')
    args = parser.parse_args()

    if args.days < 1:  args.days = 1
    if args.days > MAX_DAYS:
        print(f"⚠️  --days {args.days} vượt tối đa {MAX_DAYS} → điều chỉnh về {MAX_DAYS}")
        args.days = MAX_DAYS

    today          = datetime.now().date()
    forecast_start = today + timedelta(days=1)
    forecast_end   = today + timedelta(days=args.days)

    print("=" * 70)
    print("🔮 PREDICT FUTURE TODAY — CNN 1D+LSTM v4")
    print(f"   Hôm nay    : {today}")
    print(f"   Dự báo     : {args.days} ngày ({forecast_start} → {forecast_end})")
    print(f"   Input      : 22 biến (giống CSV model)")
    print(f"   Output     : 6 biến (temperature, precipitation, wind_speed, wind_direction, wind_gust, uv_index)")
    print(f"   MC Dropout : {not args.no_mc} | Ensemble: {not args.no_ensemble}")
    print("=" * 70)

    use_features = BASE_FEATURES  # default

    if args.no_retrain or args.multi:
        print("\n🔄 Load model live đã có...")
        artifacts = load_existing_live_model()
        use_features = artifacts['feat_cols']
        seed_path = LIVE_TRAIN_CSV if os.path.exists(LIVE_TRAIN_CSV) else CSV_PATH
        df_live = pd.read_csv(seed_path, encoding='utf-8-sig')
        df_live = _fix_datetime(df_live)
        df_live = _add_all_features(df_live)
        df_live = _clean_seed_for_inference(df_live, feat_cols=artifacts['feat_cols'],
                                            seq_len=SEQ_LEN)
        artifacts['df'] = df_live
    else:
        print(f"\n📥 BƯỚC 1: Fetch dữ liệu (CSV 2015-2025 + live API đến {today})...")
        df_live, use_features = fetch_and_combine_live_data(days_back=args.days_back)

        print(f"\n🧠 BƯỚC 2: Train model{'  (quick)' if args.quick else ''}...")
        artifacts = train_live_model(
            df_live, use_features,
            quick=args.quick,
            use_ensemble=not args.no_ensemble
        )

    print(f"\n🔮 BƯỚC 3: Dự báo {args.days} ngày từ {forecast_start}...")
    seed_df = artifacts.get('df', df_live)
    for col in artifacts['feat_cols']:
        if col not in seed_df.columns:
            seed_df[col] = 0.0

    df_pred = predict_future(artifacts, seed_df, args.days, use_mc=not args.no_mc)
    print_forecast(df_pred)

    print(f"\n💾 BƯỚC 4: Lưu kết quả...")
    save_forecast(df_pred)

    if not args.no_plot:
        print(f"\n📊 BƯỚC 5: Vẽ biểu đồ...")
        plot_future(df_pred, artifacts['tgt_cols'])

    # Save pkl cho app.py
    result_pkl = {
        'forecast_dates'    : [str(d)[:10] for d in df_pred['datetime']],
        'predictions'       : df_pred['temperature'].tolist() if 'temperature' in df_pred else [],
        'model_type'        : 'CNN_1D_LSTM_Live_v4',
        'pipeline'          : 'future_forecast',
        'has_uncertainty'   : not args.no_mc,
        'forecast_from_date': str(forecast_start),
        'last_known_date'   : str(today),
        'forecast_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'n_input_features'  : len(artifacts['feat_cols']),
        'n_output_targets'  : len(artifacts['tgt_cols']),
        'statistics': {
            'min' : float(df_pred['temperature'].min()) if 'temperature' in df_pred else 0,
            'max' : float(df_pred['temperature'].max()) if 'temperature' in df_pred else 0,
            'mean': float(df_pred['temperature'].mean()) if 'temperature' in df_pred else 0,
        },
        'df_pred_json': df_pred.to_json(orient='records', date_format='iso'),
    }
    joblib.dump(result_pkl, os.path.join(MODEL_DIR, 'future_forecast_today.pkl'))

    print("\n" + "=" * 70)
    print("✅ HOÀN TẤT — DỰ BÁO TƯƠNG LAI")
    print(f"   📅 Dự báo: {forecast_start} → {forecast_end} ({args.days} ngày)")
    print(f"   📌 Dùng forecast_next_month.py cho dự báo từ CSV (2025-01-01)")
    print("=" * 70)


if __name__ == '__main__':
    main()