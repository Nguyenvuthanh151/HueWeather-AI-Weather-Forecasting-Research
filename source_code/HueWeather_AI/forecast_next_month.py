"""
forecast_next_month.py — Dự báo TỪ CSV (tối đa 90 ngày sau thời gian cuối CSV)
⚠️  FILE NÀY CHỈ DÀNH CHO DỰ BÁO TỪ CSV — KHÔNG DÙNG CHUNG VỚI predict_future_today.py

Quy trình:
  1. Đọc oiko_hue_2015_2025.csv (2015-01-01 → 2025-01-01)
  2. Seed data = tail(SEQ_LEN) từ CSV, đầy đủ 22 biến + features mới
  3. Dự báo recursive 1–90 ngày SAU 2025-01-01
  4. So sánh với API thực tế cùng thời gian (nếu đã qua)
  5. Metrics chuẩn: MAE, RMSE, MAPE, R2
  6. Uncertainty via MC Dropout
  7. Xuất biểu đồ + CSV (prefix: forecast_)

Usage:
    python forecast_next_month.py              # Dự báo 30 ngày
    python forecast_next_month.py --days 90   # Dự báo 90 ngày (tối đa)
    python forecast_next_month.py --days 7    # Dự báo 7 ngày
    python forecast_next_month.py --no-plot   # Không vẽ biểu đồ
    python forecast_next_month.py --no-mc     # Bỏ MC Dropout
"""

import os
import json
import joblib
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ─── IMPORT FEATURE PIPELINE ─────────────────────────────────────────────────
try:
    from feature_pipeline import build_features as _fp_build, load_feature_cols as _fp_load
    _FP_AVAILABLE = True
except ImportError:
    _FP_AVAILABLE = False

# ─── CONFIG ──────────────────────────────────────────────────────────────────
_BD       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_BD, 'model')
CSV_PATH  = os.path.join(_BD, 'data', 'oiko_hue_2015_2025.csv')
PLOTS_DIR = os.path.join(_BD, 'outputs', 'plots')
LAT, LON  = 16.4697, 107.5859
SEQ_LEN   = 30
TRAIN_END = "2025-01-01"
MAX_DAYS  = 90     # ← tối đa 90 ngày từ cuối CSV
MC_SAMPLES = 20

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(os.path.join(_BD, 'outputs'), exist_ok=True)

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
    Tính xác suất mưa (%) từ lượng mưa và độ ẩm — scalar version dùng trong forecast loop.
    Nếu model đã dự báo được precipitation_probability thì dùng giá trị đó,
    hàm này chỉ là fallback khi model cũ (6 output) chưa có precipitation_probability.
    """
    if rain > 0:
        hours_est = min(rain * 0.8, 24.0)
        ph  = min(hours_est / 24.0 * 100.0, 100.0)
        pp  = min(rain / 10.0 * 40.0 + 50.0, 95.0)
        return round(max(5.0, ph * 0.5 + pp * 0.5), 1)
    else:
        return round(max(5.0, min(rh / 100.0 * 20.0, 20.0)), 1)


# ─── HELPERS ─────────────────────────────────────────────────────────────────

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


def _add_new_features(df):
    """Thêm time features + pressure_change + lag/roll + baseline cho seed CSV."""
    df = df.copy()
    if 'datetime' not in df.columns:
        return df

    # Time features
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

    # Pressure change
    if 'pressure' in df.columns:
        df['pressure_change_1d'] = df['pressure'].diff(1)
        df['pressure_change_3d'] = df['pressure'].diff(3)
        df['pressure_change_7d'] = df['pressure'].diff(7)

    # Lag & Rolling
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

    # Baseline climatology
    if 'datetime' in df.columns and 'temperature' in df.columns:
        df['_md_key'] = df['datetime'].dt.strftime('%m-%d')
        df['temp_baseline_clim'] = df.groupby('_md_key')['temperature'].transform('mean').round(3)
        if 'precipitation' in df.columns:
            df['precip_baseline_clim'] = df.groupby('_md_key')['precipitation'].transform('mean').round(3)
        df = df.drop(columns=['_md_key'], errors='ignore')

    return df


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


def _wind_dir_str(deg) -> str:
    if deg is None or (isinstance(deg, float) and np.isnan(deg)):
        return "N/A"
    dirs = ["Bắc","BĐB","ĐĐB","Đông","ĐĐN","NĐN","Nam","NTN",
            "TTN","Tây","TTB","BTB","Bắc","BĐB","ĐĐB","Đông"]
    return dirs[int((float(deg) + 11.25) / 22.5) % 16]


# ─── LOAD MODEL ──────────────────────────────────────────────────────────────

def load_multi_model():
    """Load model CSV forecast (cnn_lstm_multi.keras)."""
    from tensorflow.keras.models import load_model as _lm
    mp = os.path.join(MODEL_DIR, 'cnn_lstm_multi.keras')
    if not os.path.exists(mp):
        raise FileNotFoundError(
            f"Không tìm thấy model: {mp}\n"
            "Chạy: python train_monthly.py"
        )
    model       = _lm(mp, compile=False)
    scaler_feat = joblib.load(os.path.join(MODEL_DIR, 'scaler_feat_multi.pkl'))
    scaler_tgt  = joblib.load(os.path.join(MODEL_DIR, 'scaler_tgt_multi.pkl'))
    feat_cols   = joblib.load(os.path.join(MODEL_DIR, 'feature_cols_multi.pkl'))
    tgt_cols    = joblib.load(os.path.join(MODEL_DIR, 'target_cols_multi.pkl'))
    print(f"✅ Load model: {mp}")
    print(f"   Input  ({len(feat_cols)}): {feat_cols}")
    print(f"   Output ({len(tgt_cols)}): {tgt_cols}")

    # Load ensemble nếu có
    ensemble_models = {}
    ep = os.path.join(MODEL_DIR, 'ensemble_models.pkl')
    if os.path.exists(ep):
        ensemble_models = joblib.load(ep)
        print(f"   Ensemble: {list(ensemble_models.keys())}")

    return model, scaler_feat, scaler_tgt, feat_cols, tgt_cols, ensemble_models


# ─── PREPARE SEED (CHỈ TỪ CSV) ───────────────────────────────────────────────

def prepare_csv_seed(csv_path: str, feat_cols: list) -> pd.DataFrame:
    """
    ⚠️  CHỈ đọc từ CSV gốc (KHÔNG kéo API).
    Đây là pipeline RIÊNG cho dự báo từ CSV.
    """
    print(f"\n📂 [CSV Forecast] Đọc seed từ: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

    drop_cols = ['weather_icon', 'weather_condition',
                 'precipitation_accumulated', 'weather_code']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
    df = df[df['datetime'] <= TRAIN_END].reset_index(drop=True)

    # Thêm features đầy đủ (nếu CSV chưa có)
    df = _add_new_features(df)

    # ── Tích hợp pipeline features sau khi load CSV ────────────────────────────
    if _FP_AVAILABLE:
        try:
            _df_pipe, _pipe_cols = _fp_build(df.copy(), mode='inference')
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
                print(f"   [feature_pipeline] Thêm {len(_new_cols)} pipeline features")
        except Exception as _e:
            print(f"   [feature_pipeline] WARN: {_e}")

    df = _clean_seed_for_inference(df, feat_cols=feat_cols, seq_len=SEQ_LEN)
    last_date = df['datetime'].iloc[-1]
    print(f"   Seed đến: {last_date.date()} | {len(df):,} ngày | {len(feat_cols)} features")
    return df


# ─── RECURSIVE FORECAST (CSV PIPELINE) ───────────────────────────────────────

def recursive_forecast_csv(model, scaler_feat, scaler_tgt,
                             feat_cols, tgt_cols,
                             seed_df: pd.DataFrame,
                             n_days: int,
                             ensemble_models: dict = None,
                             use_mc: bool = True) -> pd.DataFrame:
    """
    ⚠️  Recursive forecast RIÊNG cho pipeline CSV.
    Dự báo n_days ngày sau thời gian cuối CSV.
    Kết hợp:
    - MC Dropout để có mean + std (uncertainty)
    - Ensemble blend nếu có
    Returns: DataFrame với cột uncertainty (temp_std, precip_std, ...)
    """
    import tensorflow as tf

    last_date    = seed_df['datetime'].iloc[-1]
    seed_feat    = seed_df[feat_cols].values[-SEQ_LEN:].astype(np.float32)
    np.nan_to_num(seed_feat, nan=0.0, copy=False)
    seed_feat_sc = scaler_feat.transform(seed_feat)
    history_sc   = list(seed_feat_sc)
    predictions  = []
    predictions_std = []

    print(f"🔮 [CSV Forecast] Dự báo {n_days} ngày từ {(last_date + timedelta(days=1)).date()}...")

    # Scale range để tính std
    scale_range = scaler_tgt.data_max_ - scaler_tgt.data_min_
    scale_range[scale_range == 0] = 1.0

    for step in range(n_days):
        arr = np.array(history_sc[-SEQ_LEN:]).reshape(1, SEQ_LEN, len(feat_cols))

        # MC Dropout uncertainty
        if use_mc:
            mc_preds = []
            for _ in range(MC_SAMPLES):
                p = model(arr, training=True).numpy()
                mc_preds.append(p)
            mc_preds = np.array(mc_preds)  # (MC, 1, n_tgt)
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

        # Ensemble blend
        if ensemble_models:
            X_flat = arr.mean(axis=1)  # (1, n_feat)
            for i, col in enumerate(tgt_cols):
                if col in ensemble_models:
                    try:
                        e_pred = float(ensemble_models[col]['model'].predict(X_flat)[0])
                        row[col] = 0.65 * row[col] + 0.35 * e_pred
                    except Exception:
                        pass

        # Clamp vật lý
        row['temperature']   = max(5.0, min(45.0,  row.get('temperature', 25)))
        row['precipitation'] = max(0.0,             row.get('precipitation', 0))
        row['wind_speed']    = max(0.0,             row.get('wind_speed', 0))
        row['wind_gust']     = max(row.get('wind_speed', 0), row.get('wind_gust', 0))
        row['uv_index']      = max(0.0, min(15.0,  row.get('uv_index', 0)))

        # Tính / clamp precipitation_probability
        # Ưu tiên: (1) model đã dự báo (7-output) → clamp 0–100
        #          (2) fallback: tính từ precipitation + relative_humidity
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

    dates  = [last_date + timedelta(days=i+1) for i in range(n_days)]
    df_out = pd.DataFrame(predictions)
    df_std = pd.DataFrame(predictions_std)
    df_out = pd.concat([df_out, df_std], axis=1)
    df_out.insert(0, 'datetime', pd.to_datetime([d.date() for d in dates]))

    if 'precipitation' in df_out.columns:
        df_out['precipitation_accumulated'] = df_out['precipitation'].cumsum().round(2)

    return df_out


# ─── PRINT & SO SÁNH ─────────────────────────────────────────────────────────

def print_forecast(df_pred: pd.DataFrame, df_actual: pd.DataFrame = None):
    print("\n" + "=" * 70)
    print(f"KẾT QUẢ DỰ BÁO TỪ CSV — {len(df_pred)} NGÀY SAU {TRAIN_END}")
    print("=" * 70)
    for _, row in df_pred.iterrows():
        d = str(row['datetime'].date())
        temp_std = row.get('temperature_std', None)
        std_str  = f" ±{temp_std:.1f}" if (temp_std is not None and temp_std > 0) else ""
        print(f"\n  {d}")
        if 'temperature' in row:
            print(f"    Nhiệt độ  : {row['temperature']:.1f}°C{std_str}")
        if 'precipitation' in row:
            pp = row.get('precipitation_probability', 0) or 0
            print(f"    Mưa       : {row['precipitation']:.1f} mm  (XS {pp:.0f}%)")
        if 'wind_speed' in row:
            wd = row.get('wind_direction', 0) or 0
            wg = row.get('wind_gust', row['wind_speed']) or row['wind_speed']
            print(f"    Gió       : {row['wind_speed']:.1f} m/s {_wind_dir_str(wd)} (giật {wg:.1f})")
        if 'uv_index' in row:
            print(f"    UV index  : {row['uv_index']:.1f}")
        print("  " + "-" * 50)
    if 'temperature' in df_pred:
        print(f"\n  Nhiệt độ: TB={df_pred['temperature'].mean():.1f}°C | "
              f"Min={df_pred['temperature'].min():.1f} | Max={df_pred['temperature'].max():.1f}")
    if 'precipitation' in df_pred:
        print(f"  Tổng mưa: {df_pred['precipitation'].sum():.1f} mm")


def compare_with_actual(df_pred: pd.DataFrame,
                         df_actual: pd.DataFrame,
                         tgt_cols: list) -> dict:
    """So sánh AI vs API thực tế với metrics đầy đủ."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    results = {}
    print("\n📊 So sánh AI vs API thực tế (MAE / RMSE / MAPE / R2):")
    print("  " + "-" * 72)
    for col in tgt_cols:
        if col not in df_pred.columns or col not in df_actual.columns:
            continue
        try:
            merged = df_pred[['datetime', col]].merge(
                df_actual[['datetime', col]].rename(columns={col: col+'_actual'}),
                on='datetime', how='inner'
            )
            if len(merged) < 2:
                continue
            ai_v  = pd.to_numeric(merged[col], errors='coerce').values
            api_v = pd.to_numeric(merged[col+'_actual'], errors='coerce').values
            mask  = np.isfinite(ai_v) & np.isfinite(api_v)
            if mask.sum() < 2:
                continue
            ai_v, api_v = ai_v[mask], api_v[mask]
            mae  = float(mean_absolute_error(api_v, ai_v))
            rmse = float(np.sqrt(mean_squared_error(api_v, ai_v)))
            mape_mask = api_v != 0
            mape = float(np.mean(np.abs((api_v[mape_mask] - ai_v[mape_mask]) / api_v[mape_mask])) * 100) \
                   if mape_mask.sum() > 0 else float('nan')
            try:    r2 = float(r2_score(api_v, ai_v))
            except: r2 = 0.0
            flag = '✅' if r2 > 0 else '⚠️'
            mape_s = f"{mape:.1f}%" if not np.isnan(mape) else "N/A"
            print(f"  {col:<28}: MAE={mae:.3f} | RMSE={rmse:.3f} | MAPE={mape_s} | R2={r2:.3f} {flag}")
            results[col] = {'mae': mae, 'rmse': rmse, 'mape': mape, 'r2': r2, 'n': int(mask.sum())}
        except Exception as e:
            print(f"  {col}: Error — {e}")
    print("  " + "-" * 72)
    return results


# ─── PLOT ─────────────────────────────────────────────────────────────────────

def plot_comparison(df_pred: pd.DataFrame, df_actual: pd.DataFrame,
                     tgt_cols: list, metrics: dict = None):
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
    axes_flat = axes.flatten() if n > 1 else [axes]

    title = (f"Dự báo Thời tiết Huế TỪ CSV — {len(df_pred)} ngày\n"
             f"CNN 1D+LSTM | {df_pred['datetime'].iloc[0].date()} → {df_pred['datetime'].iloc[-1].date()}")
    fig.suptitle(title, fontsize=11, fontweight='bold')

    unit_map = {'temperature': '°C', 'precipitation': 'mm',
                'wind_speed': 'm/s', 'wind_direction': '°',
                'wind_gust': 'm/s', 'uv_index': ''}
    dates = df_pred['datetime']

    for i, col in enumerate(tgt_cols):
        if i >= len(axes_flat): break
        ax = axes_flat[i]

        if col in df_pred.columns:
            yp = df_pred[col].values
            if col == 'precipitation':
                ax.bar(dates, yp, color='#3498db', alpha=0.75, width=0.6, label='Dự báo AI')
            else:
                ax.plot(dates, yp, color='#e74c3c', lw=2, marker='o', ms=4, label='Dự báo AI')
            # Uncertainty band
            std_col = f'{col}_std'
            if std_col in df_pred.columns:
                std_v = df_pred[std_col].values
                ax.fill_between(dates, yp - 1.96*std_v, yp + 1.96*std_v,
                                alpha=0.2, color='#e74c3c', label='95% CI')

        if df_actual is not None and col in df_actual.columns:
            df_a = df_actual[df_actual['datetime'].isin(dates)]
            if len(df_a) > 0:
                if col == 'precipitation':
                    ax.bar(df_a['datetime'], df_a[col], color='#2c3e50',
                           alpha=0.5, width=0.35, label='Thực tế API')
                else:
                    ax.plot(df_a['datetime'], df_a[col], color='#27ae60',
                            lw=2, ls='--', marker='s', ms=4, label='Thực tế API')

        m_str = ""
        if metrics and col in metrics:
            m = metrics[col]
            mape_s = f"{m['mape']:.1f}%" if m.get('mape') and not np.isnan(m['mape']) else ""
            m_str = f"\nMAE={m['mae']:.2f} | RMSE={m['rmse']:.2f} | {mape_s}"

        unit = unit_map.get(col, '')
        ax.set_title(f"{col} [{unit}]{m_str}", fontsize=9, fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(dates) // 10)))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"forecast_vs_api_{ts}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Biểu đồ: {path}")
    return path


# ─── LIVE MODE (tương thích ngược) ───────────────────────────────────────────

def forecast_live_mode(n_days, quick=False, days_back=540):
    """Temperature only. GIỮ NGUYÊN tương thích ngược."""
    print("\n" + "=" * 70)
    print("LIVE MODE — Temperature only (tương thích ngược)")
    print("=" * 70)
    from train_monthly import train_on_api_data
    FEATURE = "temperature (degC)"

    def _cb(step, pct, text):
        print(f"  [{step:5s}] {pct:3d}% — {text}")

    result   = train_on_api_data(quick=quick, progress_callback=_cb, days_back=days_back)
    df_live  = result['df_live']
    model    = result['model']
    sc_X     = result['scaler_X']
    sc_y     = result['scaler_y']
    temps    = df_live[FEATURE].values
    last_d   = df_live['datetime'].iloc[-1]
    preds, cur = [], list(temps[-SEQ_LEN:])
    for _ in range(n_days):
        arr = np.array(cur[-SEQ_LEN:]).reshape(1, SEQ_LEN, 1)
        sc  = sc_X.transform(arr.reshape(-1, 1)).reshape(arr.shape)
        p   = float(sc_y.inverse_transform(model.predict(sc, verbose=0))[0, 0])
        preds.append(p)
        cur.append(p)
    dates = [last_d + timedelta(days=i+1) for i in range(n_days)]
    print(f"\nDự báo nhiệt độ {n_days} ngày:")
    for d, p in zip(dates, preds):
        print(f"  {d.date()} : {p:.2f}°C")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Dự báo TỪ CSV (tối đa 90 ngày sau 2025-01-01) — CSV PIPELINE RIÊNG'
    )
    parser.add_argument('--days',    type=int, default=30,
                        help=f'Số ngày dự báo (1-{MAX_DAYS}, mặc định 30)')
    parser.add_argument('--live',    action='store_true')
    parser.add_argument('--quick',   action='store_true')
    parser.add_argument('--days-back', type=int, default=540)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-mc',   action='store_true',
                        help='Bỏ Monte Carlo Dropout (nhanh hơn, không có uncertainty)')
    parser.add_argument('--multi',   action='store_true')
    args = parser.parse_args()

    # Giới hạn 90 ngày
    if args.days < 1:
        args.days = 1
    if args.days > MAX_DAYS:
        print(f"⚠️  --days {args.days} vượt tối đa {MAX_DAYS} → điều chỉnh về {MAX_DAYS}")
        args.days = MAX_DAYS

    print("=" * 70)
    print("📅 DỰ BÁO THỜI TIẾT TỪ CSV — CNN 1D + LSTM | v4")
    print(f"   ⚠️  Pipeline RIÊNG: Dự báo từ CSV gốc (KHÔNG kéo API live)")
    print(f"   Số ngày: {args.days} (tối đa {MAX_DAYS})")
    print(f"   Dữ liệu CSV kết thúc: {TRAIN_END}")
    print(f"   MC Dropout: {not args.no_mc}")
    print("=" * 70)

    if args.live:
        forecast_live_mode(args.days, quick=args.quick, days_back=args.days_back)
        exit(0)

    from weather_api import fetch_enriched_daily, OpenMeteoError

    # 1. Load model
    model, scaler_feat, scaler_tgt, feat_cols, tgt_cols, ensemble_models = load_multi_model()

    # Hiển thị metrics từ training
    mr_path = os.path.join(MODEL_DIR, 'multi_results.json')
    if os.path.exists(mr_path):
        with open(mr_path, 'r', encoding='utf-8') as f:
            mr = json.load(f)
        n_feat_str = mr.get('n_features', len(feat_cols))
        print(f"\n📊 Metrics training ({n_feat_str} biến | {mr.get('data_range','')}):")
        print("  " + "-" * 70)
        for col, m in mr.get('metrics_per_target', {}).items():
            mape_s = f"{m.get('mape',0):.1f}%" if m.get('mape') else "N/A"
            flag = '✅' if m.get('r2', 0) > 0 else '⚠️'
            print(f"  {col:<28}: RMSE={m.get('rmse',0):.3f} | MAE={m.get('mae',0):.3f} "
                  f"| MAPE={mape_s} | R2={m.get('r2',0):.3f} {flag}")
        print("  " + "-" * 70)

    # 2. Seed data — CHỈ TỪ CSV (pipeline riêng)
    seed_df = prepare_csv_seed(CSV_PATH, feat_cols)

    # Ngày bắt đầu dự báo (ngày đầu tiên sau TRAIN_END)
    csv_last_date = seed_df['datetime'].iloc[-1]
    FORECAST_START = csv_last_date.date() + timedelta(days=1)
    forecast_end   = FORECAST_START + timedelta(days=args.days - 1)

    print(f"\n🔮 Dự báo: {FORECAST_START} → {forecast_end} ({args.days} ngày)")

    # 3. Forecast (CSV pipeline riêng)
    df_pred = recursive_forecast_csv(
        model, scaler_feat, scaler_tgt,
        feat_cols, tgt_cols, seed_df,
        n_days=args.days,
        ensemble_models=ensemble_models if ensemble_models else None,
        use_mc=not args.no_mc
    )

    # 4. Lấy dữ liệu thực tế từ API (nếu khoảng đã qua)
    df_actual = None
    start_str = FORECAST_START.strftime('%Y-%m-%d')
    end_str   = forecast_end.strftime('%Y-%m-%d')
    arc_lim   = (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')

    if end_str <= arc_lim:
        print(f"\n🌐 Lấy dữ liệu thực tế API ({start_str} → {end_str})...")
        try:
            df_actual = fetch_enriched_daily(LAT, LON, start_str, end_str)
            df_actual['datetime'] = pd.to_datetime(df_actual['datetime'])
            print(f"   ✅ OK: {len(df_actual)} ngày")
        except OpenMeteoError as e:
            print(f"   ⚠️ Không lấy được: {e}")
    else:
        print(f"\n📅 Khoảng dự báo ({start_str} → {end_str}) là tương lai — chưa có dữ liệu API")

    # 5. In kết quả
    print_forecast(df_pred, df_actual)

    # 6. So sánh metrics AI vs API
    metrics = {}
    if df_actual is not None:
        metrics = compare_with_actual(df_pred, df_actual, tgt_cols)

    # 7. Lưu CSV (prefix forecast_ — TÁCH BIỆT với future_forecast_)
    ts  = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_csv = os.path.join(_BD, "outputs", f"forecast_{ts}.csv")
    df_pred.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n💾 Kết quả CSV: {out_csv}")

    # Lưu metrics
    if metrics:
        out_json = os.path.join(_BD, "outputs", f"forecast_metrics_{ts}.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump({
                'forecast_days': args.days,
                'forecast_range': f"{FORECAST_START} → {forecast_end}",
                'pipeline': 'csv_forecast',
                'metrics': metrics,
                'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            }, f, ensure_ascii=False, indent=2)
        print(f"💾 Metrics JSON: {out_json}")

    # 8. Plot
    if not args.no_plot:
        plot_comparison(df_pred, df_actual, tgt_cols, metrics)

    # 9. Save pkl cho app.py
    result_pkl = {
        'forecast_dates'     : [str(d.date()) for d in df_pred['datetime']],
        'predictions'        : df_pred['temperature'].tolist() if 'temperature' in df_pred else [],
        'model_type'         : 'CNN_1D_LSTM_CSV_Forecast_v4',
        'last_known_date'    : TRAIN_END,
        'forecast_timestamp' : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'pipeline'           : 'csv_forecast',
        'has_uncertainty'    : not args.no_mc,
        'statistics': {
            'min' : float(df_pred['temperature'].min()) if 'temperature' in df_pred else 0,
            'max' : float(df_pred['temperature'].max()) if 'temperature' in df_pred else 0,
            'mean': float(df_pred['temperature'].mean()) if 'temperature' in df_pred else 0,
        },
        'df_pred_json': df_pred.to_json(orient='records', date_format='iso'),
        'metrics': metrics,
    }
    joblib.dump(result_pkl, os.path.join(MODEL_DIR, 'next_month_forecast.pkl'))

    print("\n" + "=" * 70)
    print("✅ HOÀN TẤT — DỰ BÁO TỪ CSV")
    print(f"   CSV output: outputs/forecast_{ts}.csv")
    print(f"   📌 Dùng predict_future_today.py cho dự báo từ ngày hiện tại")
    print("=" * 70)


if __name__ == '__main__':
    main()