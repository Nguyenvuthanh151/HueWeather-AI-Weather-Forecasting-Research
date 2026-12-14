"""
app.py — Dự báo Thời tiết Huế — CNN 1D + LSTM
HUTECH - Robot và AI - 2026

Logic dữ liệu:
  CSV gốc (hourly) : data/oiko_hue_2015_to_2025.csv   (5 biến gốc)
  CSV daily (model): data/oiko_hue_2015_2025.csv       (22 biến sau merge)
  Live CSV         : data/live_training_data.csv       (dự báo tương lai)

Input model  (22): 10 biến gốc + 11 biến mới (shortwave_radiation, ...)
Output model  (6): temperature, precipitation,
                   wind_speed, wind_direction, wind_gust, uv_index

Menu:
  🏠 Trang chủ         — thông tin model + metrics tổng quan
  📊 Dự báo CSV        — dự báo tối đa 90 ngày sau 2025-01-01, so sánh API thật
  🔮 Dự báo Tương lai  — fetch live → train → dự báo từ TODAY+1
  📈 Metrics & Đánh giá — RMSE/MAE/Bias/R²/Classification + Evaluation report
  ℹ️ Hướng dẫn
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
import traceback
from datetime import datetime, timedelta

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from weather_api import (
    fetch_enriched_daily, map_weather_code, get_weather_alerts, OpenMeteoError,
    fetch_open_meteo_forecast, fetch_daily_archive
)
from train_monthly import (
    load_model_data, train_on_api_data,
    create_sequences, MODEL_FEATURES, MODEL_TARGETS,
    MULTI_FEATURES, MULTI_TARGETS, SEQ_LEN, TRAIN_START, TRAIN_END
)

# ─── INLINE DATA CLEANING ────────────────────────────────────────────────────

_PHYSICAL_BOUNDS = {
    'temperature':               (5.0,   42.0),
    'dewpoint_temperature':      (0.0,   35.0),
    'relative_humidity':         (20.0, 100.0),
    'wind_speed':                (0.0,   25.0),
    'wind_direction':            (0.0,  360.0),
    'precipitation':             (0.0,  400.0),
    'precipitation_probability': (0.0,  100.0),
    'cloud_cover':               (0.0,  100.0),
    'pressure':                  (970.0, 1040.0),
    'wind_gust':                 (0.0,  130.0),
    'uv_index':                  (0.0,   12.0),
}


def _calc_precip_prob_scalar(rain: float, rh: float = 75.0) -> float:
    """
    Tính xác suất mưa (%) từ lượng mưa và độ ẩm.
    Fallback khi model cũ (6 output) chưa có precipitation_probability trong tgt_cols.
    """
    if rain > 0:
        hours_est = min(rain * 0.8, 24.0)
        ph  = min(hours_est / 24.0 * 100.0, 100.0)
        pp  = min(rain / 10.0 * 40.0 + 50.0, 95.0)
        return round(max(5.0, ph * 0.5 + pp * 0.5), 1)
    else:
        return round(max(5.0, min(rh / 100.0 * 20.0, 20.0)), 1)

def _clean_seed_for_inference(df, feat_cols, seq_len=30, verbose=False):
    df = df.copy()
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0
            continue
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].isna().any():
            df[col] = df[col].interpolate(method='linear', limit_direction='both').ffill().bfill()
            if df[col].isna().any():
                med = df[col].median()
                df[col] = df[col].fillna(med if pd.notna(med) else 0.0)
    for col in feat_cols:
        if col in _PHYSICAL_BOUNDS and col in df.columns:
            lo, hi = _PHYSICAL_BOUNDS[col]
            df[col] = df[col].clip(lower=lo, upper=hi)
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dự báo Thời tiết Huế",
    layout="wide",
    page_icon="🌤️"
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header{font-size:2.4rem;font-weight:bold;color:#1565c0;text-align:center;
               margin-bottom:.4rem;letter-spacing:-.5px}
  .sub-header{font-size:1.05rem;color:#546e7a;text-align:center;margin-bottom:1.8rem;letter-spacing:.3px}
  .info-box{background:#e3f2fd;padding:14px 18px;border-radius:10px;
            border-left:5px solid #1976d2;margin-bottom:12px}
  .success-box{background:#e8f5e9;padding:14px 18px;border-radius:10px;
               border-left:5px solid #388e3c;margin-bottom:12px}
  .warning-box{background:#fff8e1;padding:14px 18px;border-radius:10px;
               border-left:5px solid #f9a825;margin-bottom:12px}
  .metric-card{background:#fafafa;padding:16px;border-radius:10px;text-align:center;
               box-shadow:0 1px 4px rgba(0,0,0,.1);border:1px solid #eee}
  .metric-value{font-size:1.7rem;font-weight:700;color:#1565c0}
  .metric-label{font-size:.82rem;color:#777;margin-top:5px}
  .metric-flag{margin-top:6px;font-size:.82rem}
  .wcard{color:#fff;padding:14px;border-radius:12px;margin-bottom:10px;
         box-shadow:0 3px 8px rgba(0,0,0,.18)}
  .wcard-date{font-size:.78rem;opacity:.88;margin-bottom:2px}
  .wcard-temp{font-size:1.9rem;font-weight:700;margin:3px 0}
  .wcard-cond{font-size:.92rem;margin-bottom:6px}
  .wcard-detail{font-size:.78rem;opacity:.92;line-height:1.65}
  .badge{display:inline-block;background:rgba(220,53,69,.82);color:#fff;
         border-radius:20px;padding:2px 9px;font-size:.73rem;margin:2px 2px 0 0;font-weight:600}
  .section-title{font-size:1.15rem;font-weight:600;color:#1565c0;
                 border-bottom:2px solid #bbdefb;padding-bottom:4px;margin:18px 0 10px}

  /* ── Alert card grid ── */
  .alert-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(195px,1fr));
              gap:12px;margin:12px 0 20px}
  .ac{border-radius:14px;padding:14px 15px 12px;color:#fff;position:relative;
      overflow:hidden;box-shadow:0 4px 16px rgba(0,0,0,.20);
      transition:transform .18s ease,box-shadow .18s ease}
  .ac:hover{transform:translateY(-3px);box-shadow:0 10px 24px rgba(0,0,0,.28)}
  .ac::before{content:"";position:absolute;top:0;left:0;right:0;height:3px;border-radius:14px 14px 0 0}
  .ac.c-storm::before    {background:linear-gradient(90deg,#7c3aed,#4f46e5)}
  .ac.c-rain::before     {background:linear-gradient(90deg,#0ea5e9,#06b6d4)}
  .ac.c-heat::before     {background:linear-gradient(90deg,#f97316,#ef4444)}
  .ac.c-lightning::before{background:linear-gradient(90deg,#a855f7,#ec4899)}
  .ac.c-flood::before    {background:linear-gradient(90deg,#dc2626,#ea580c)}
  .ac.c-mix::before      {background:linear-gradient(90deg,#64748b,#475569)}
  .ac-hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:7px}
  .ac-date{font-size:.70rem;font-weight:700;letter-spacing:.5px;text-transform:uppercase;opacity:.78}
  .ac-icon{font-size:1.55rem;line-height:1}
  .ac-temp{font-size:1.22rem;font-weight:800;margin-bottom:3px;letter-spacing:-.3px}
  .ac-temp span{font-size:.74rem;font-weight:400;opacity:.65;margin-left:3px}
  .ac-meta{font-size:.71rem;line-height:1.72;opacity:.80;margin-bottom:7px}
  .ac-meta b{opacity:1;font-weight:700}
  .ac-badges{display:flex;flex-wrap:wrap;gap:4px;padding-top:6px;
             border-top:1px solid rgba(255,255,255,.18)}
  .ac-b{background:rgba(0,0,0,.20);border:1px solid rgba(255,255,255,.22);
        color:#fff;border-radius:20px;padding:2px 8px;font-size:.67rem;font-weight:700}

  /* ── Advice cards ── */
  .adv-wrap{margin:18px 0 8px}
  .adv-day-header{font-size:1.0rem;font-weight:700;color:#1e293b;
                  padding:10px 0 6px;border-bottom:2px solid #e2e8f0;
                  margin-bottom:10px;display:flex;align-items:center;gap:8px}
  .adv-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;margin-bottom:16px}
  .adv-card{border-radius:12px;padding:13px 15px;display:flex;align-items:flex-start;
            gap:11px;border:1px solid rgba(0,0,0,.07);
            box-shadow:0 2px 8px rgba(0,0,0,.06);transition:transform .15s ease}
  .adv-card:hover{transform:translateY(-2px)}
  .adv-icon{font-size:1.6rem;flex-shrink:0;margin-top:1px;line-height:1}
  .adv-body{}
  .adv-title{font-size:.82rem;font-weight:700;margin-bottom:3px}
  .adv-text{font-size:.78rem;line-height:1.55;color:#374151}
  .adv-urgent{background:#fff1f2;border-left:4px solid #e11d48}
  .adv-urgent .adv-title{color:#be123c}
  .adv-warn{background:#fffbeb;border-left:4px solid #f59e0b}
  .adv-warn .adv-title{color:#b45309}
  .adv-info{background:#eff6ff;border-left:4px solid #3b82f6}
  .adv-info .adv-title{color:#1d4ed8}
  .adv-ok{background:#f0fdf4;border-left:4px solid #22c55e}
  .adv-ok .adv-title{color:#15803d}
  .adv-purple{background:#faf5ff;border-left:4px solid #8b5cf6}
  .adv-purple .adv-title{color:#6d28d9}
  .adv-teal{background:#f0fdfa;border-left:4px solid #14b8a6}
  .adv-teal .adv-title{color:#0f766e}
  .adv-summary{background:linear-gradient(135deg,#1e3a5f,#2563eb);
               color:#fff;border-radius:14px;padding:16px 20px;
               margin:14px 0 20px;box-shadow:0 4px 16px rgba(37,99,235,.25)}
  .adv-summary h4{margin:0 0 8px;font-size:1.0rem;font-weight:700}
  .adv-summary-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:8px}
  .adv-stat{background:rgba(255,255,255,.13);border-radius:8px;
            padding:8px 12px;font-size:.78rem}
  .adv-stat b{font-size:.95rem;display:block;margin-bottom:2px}

  /* ── Config box ── */
  .cfg-wrap{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:12px 0}
  .cfg-box{background:#f8fafc;border-radius:12px;padding:16px 20px;border:1px solid #e2e8f0}
  .cfg-box h4{margin:0 0 10px;font-size:.95rem;color:#1565c0}
  .cfg-row{display:flex;justify-content:space-between;font-size:.82rem;
           padding:4px 0;border-bottom:1px solid #f1f5f9;color:#374151}
  .cfg-row span{font-weight:600;color:#1565c0}
  .cfg-tag{display:inline-block;background:#dbeafe;color:#1d4ed8;
           border-radius:6px;padding:2px 8px;font-size:.75rem;
           margin:2px 3px 2px 0;font-weight:500}
</style>
""", unsafe_allow_html=True)

# ─── CONFIG ──────────────────────────────────────────────────────────────────
_BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(_BASE_DIR, "model")
CSV_PATH       = os.path.join(_BASE_DIR, "data", "oiko_hue_2015_2025.csv")
HOURLY_CSV     = os.path.join(_BASE_DIR, "data", "oiko_hue_2015_to_2025.csv")
LIVE_CSV       = os.path.join(_BASE_DIR, "data", "live_training_data.csv")
PLOTS_DIR      = os.path.join(_BASE_DIR, "outputs", "plots")
OUT_DIR        = os.path.join(_BASE_DIR, "outputs")
LAT, LON       = 16.4697, 107.5859
TRAIN_END_DATE = datetime.strptime(TRAIN_END, "%Y-%m-%d").date()
FORECAST_START = TRAIN_END_DATE + timedelta(days=1)   # 2025-01-02

UNIT_MAP = {
    'temperature': '°C', 'precipitation': 'mm',
    'precipitation_probability': '%', 'wind_speed': 'm/s',
    'wind_direction': '°', 'wind_gust': 'm/s', 'uv_index': ''
}

# 22 biến input — đồng bộ với predict_future_today.py
_BASE_FEATURES = [
    'temperature', 'dewpoint_temperature', 'relative_humidity',
    'wind_speed', 'wind_direction', 'precipitation',
    'cloud_cover', 'pressure', 'wind_gust', 'uv_index',
]
_NEW_FEATURES = [
    'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
    'wind_u_component_10m', 'wind_v_component_10m',
]
ALL_INPUT_FEATURES = _BASE_FEATURES + _NEW_FEATURES  # 22 biến


# ─── LOAD MODEL ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_multi_model():
    r = {'model': None, 'scaler_feat': None, 'scaler_tgt': None,
         'feat_cols': None, 'tgt_cols': None, 'name': None}
    for name, sf, st_, fc, tc in [
        ('cnn_lstm_multi',
         'scaler_feat_multi', 'scaler_tgt_multi',
         'feature_cols_multi', 'target_cols_multi'),
        ('cnn_lstm_live_multi',
         'scaler_feat_live_multi', 'scaler_tgt_live_multi',
         'feat_cols_live_multi', 'tgt_cols_live_multi'),
    ]:
        mp = os.path.join(MODEL_DIR, f'{name}.keras')
        if os.path.exists(mp):
            try:
                r['model']       = load_model(mp, compile=False)
                r['scaler_feat'] = joblib.load(os.path.join(MODEL_DIR, f'{sf}.pkl'))
                r['scaler_tgt']  = joblib.load(os.path.join(MODEL_DIR, f'{st_}.pkl'))
                r['feat_cols']   = joblib.load(os.path.join(MODEL_DIR, f'{fc}.pkl'))
                r['tgt_cols']    = joblib.load(os.path.join(MODEL_DIR, f'{tc}.pkl'))
                r['name']        = name
                break
            except Exception:
                continue
    return r


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def _wind_dir(deg) -> str:
    if deg is None or (isinstance(deg, float) and np.isnan(deg)):
        return "—"
    dirs = ["Bắc","BĐB","ĐĐB","Đông","ĐĐN","NĐN","Nam","NTN",
            "TTN","Tây","TTB","BTB","Bắc","BĐB","ĐĐB","Đông"]
    return dirs[int((float(deg) + 11.25) / 22.5) % 16]


def recursive_forecast(model_res: dict, seed_df: pd.DataFrame,
                       n_days: int) -> pd.DataFrame:
    """Recursive forecast cho trang Dự báo CSV — bắt đầu từ last_date+1."""
    model       = model_res['model']
    scaler_feat = model_res['scaler_feat']
    scaler_tgt  = model_res['scaler_tgt']
    feat_cols   = model_res['feat_cols']
    tgt_cols    = model_res['tgt_cols']

    seed_df = _clean_seed_for_inference(seed_df, feat_cols=feat_cols,
                                        seq_len=SEQ_LEN, verbose=False)

    last_date    = seed_df['datetime'].iloc[-1]
    seed_feat    = seed_df[feat_cols].values[-SEQ_LEN:].astype(np.float32)
    np.nan_to_num(seed_feat, nan=0.0, copy=False)
    seed_feat_sc = scaler_feat.transform(seed_feat)
    history_sc   = list(seed_feat_sc)
    predictions  = []

    for _ in range(n_days):
        arr     = np.array(history_sc[-SEQ_LEN:]).reshape(1, SEQ_LEN, len(feat_cols))
        pred_sc = model.predict(arr, verbose=0)
        pred    = scaler_tgt.inverse_transform(
                    np.nan_to_num(pred_sc, nan=0.0, posinf=0.0, neginf=0.0))
        row = dict(zip(tgt_cols, pred[0].tolist()))

        row['temperature']   = max(5.0,  min(45.0,  row.get('temperature', 25)))
        row['precipitation'] = max(0.0,             row.get('precipitation', 0))
        row['wind_speed']    = max(0.0,             row.get('wind_speed', 0))
        row['wind_gust']     = max(row.get('wind_speed', 0), row.get('wind_gust', 0))
        row['uv_index']      = max(0.0,  min(15.0,  row.get('uv_index', 0)))

        # Tính / clamp precipitation_probability
        # Ưu tiên: (1) model 7-output đã dự báo → clamp 0–100
        #          (2) fallback: tính từ precipitation + relative_humidity
        if 'precipitation_probability' in row and row['precipitation_probability'] > 0:
            row['precipitation_probability'] = max(0.0, min(100.0,
                row['precipitation_probability']))
        else:
            rh_now = float(seed_df['relative_humidity'].iloc[-1]) \
                     if 'relative_humidity' in seed_df.columns else 75.0
            row['precipitation_probability'] = _calc_precip_prob_scalar(
                row['precipitation'], rh_now)

        rain = row.get('precipitation', 0)
        row['weather_code'] = 63 if rain > 10 else (61 if rain > 0.5 else 1)
        row.update(get_weather_alerts(row))
        predictions.append(row)

        next_feat = np.array([
            row.get(c, seed_feat[-1, i]) for i, c in enumerate(feat_cols)
        ]).reshape(1, -1)
        history_sc.append(scaler_feat.transform(next_feat)[0])

    dates  = [last_date + timedelta(days=i+1) for i in range(n_days)]
    df_out = pd.DataFrame(predictions)
    df_out.insert(0, 'datetime', pd.to_datetime([d.date() for d in dates]))
    if 'precipitation' in df_out.columns:
        df_out['precipitation_accumulated'] = df_out['precipitation'].cumsum()
    return df_out


def render_weather_card(row: dict) -> str:
    cond, icon = map_weather_code(row.get('weather_code', 1))
    temp  = float(row.get('temperature', 25) or 25)
    rain  = float(row.get('precipitation', 0) or 0)
    ws    = float(row.get('wind_speed', 0) or 0)
    wg    = float(row.get('wind_gust', ws) or ws)
    uv    = float(row.get('uv_index', 0) or 0)
    wd    = float(row.get('wind_direction', 0) or 0)
    dt    = str(row.get('datetime', ''))[:10]

    # Lấy XS mưa: ưu tiên từ model, fallback tính từ rain + humidity
    rainp = float(row.get('precipitation_probability') or 0)
    if rainp == 0:
        rh_now = float(row.get('relative_humidity', 75) or 75)
        rainp  = _calc_precip_prob_scalar(rain, rh_now)

    if temp >= 35:   bg = "linear-gradient(135deg,#ff6b6b,#ee5a24)"
    elif temp >= 28: bg = "linear-gradient(135deg,#f7971e,#ffd200)"
    elif temp >= 20: bg = "linear-gradient(135deg,#4facfe,#00c9ff)"
    else:            bg = "linear-gradient(135deg,#43e97b,#1abc9c)"

    # Màu XS mưa
    pp_color = '#27ae60' if rainp < 30 else ('#f39c12' if rainp < 60 else '#e74c3c')

    alerts_html = ""
    if row.get('storm'):      alerts_html += '<span class="badge">⛈️ Dông</span>'
    if row.get('heavy_rain'): alerts_html += '<span class="badge">🌊 Mưa lớn</span>'
    if row.get('heatwave'):   alerts_html += '<span class="badge">🔥 Nắng nóng</span>'
    if row.get('lightning'):  alerts_html += '<span class="badge">⚡ Sét</span>'
    if row.get('flood_risk'): alerts_html += '<span class="badge">🚨 Nguy cơ lũ</span>'

    return f"""
<div class="wcard" style="background:{bg}">
  <div class="wcard-date">📅 {dt}</div>
  <div class="wcard-temp">{icon} {temp:.1f}°C</div>
  <div class="wcard-cond">{cond}</div>
  <div class="wcard-detail">
    🌧️ Mưa <b>{rain:.1f} mm</b>
    (<span style="color:{pp_color};font-weight:700">XS {rainp:.0f}%</span>) &nbsp;|&nbsp;
    💨 Gió <b>{ws:.1f}</b> m/s {_wind_dir(wd)} (giật {wg:.1f})<br>
    ☀️ UV <b>{uv:.1f}</b>
  </div>
  {f'<div style="margin-top:5px">{alerts_html}</div>' if alerts_html else ""}
</div>"""


# ─── ENGINE LỜI KHUYÊN ───────────────────────────────────────────────────────

def _get_advice_for_day(row: dict) -> list:
    advices = []
    temp   = float(row.get('temperature', 25) or 25)
    rain   = float(row.get('precipitation', 0) or 0)
    ws     = float(row.get('wind_speed', 0) or 0)
    wg     = float(row.get('wind_gust', ws) or ws)
    uv     = float(row.get('uv_index', 0) or 0)
    hum    = float(row.get('relative_humidity', 75) or 75)
    pres   = float(row.get('pressure', 1010) or 1010)
    vis    = float(row.get('visibility', 10000) or 10000)
    soil_m = float(row.get('soil_moisture_0_1cm', 0.2) or 0.2)
    soil_t = float(row.get('soil_temperature_0cm', temp) or temp)

    dt_raw = str(row.get('datetime', ''))[:10]
    try:
        import datetime as _dt
        month = _dt.date.fromisoformat(dt_raw).month
    except Exception:
        month = 6

    storm      = bool(row.get('storm', False))
    heavy_rain = bool(row.get('heavy_rain', False))
    heatwave   = bool(row.get('heatwave', False))
    lightning  = bool(row.get('lightning', False))
    flood_risk = bool(row.get('flood_risk', False))

    if flood_risk or rain > 150:
        advices.append({'icon':'🚨','cls':'urgent','title':'NGUY CƠ LŨ LỤT NGHIÊM TRỌNG',
            'text':f'Lượng mưa {rain:.0f} mm. Di chuyển đến vùng cao hơn, theo dõi cảnh báo Ban PCTL TT-Huế.'})
    elif rain > 80:
        advices.append({'icon':'🌊','cls':'urgent','title':'Cảnh báo ngập úng đô thị',
            'text':f'Mưa {rain:.0f} mm có thể gây ngập đường trũng. Tránh vùng ngập, không qua cầu nhỏ.'})
    elif soil_m > 0.45 and rain > 30:
        advices.append({'icon':'💧','cls':'warn','title':'Đất bão hòa — nguy cơ sạt lở',
            'text':'Tránh đường ven đồi, theo dõi bản tin thiên tai.'})

    if storm or lightning:
        advices.append({'icon':'⛈️','cls':'urgent','title':'Dông sét — Ở trong nhà!',
            'text':'Không trú dưới cây cao, gần cột điện. Rút phích cắm điện tử. Không ra biển, sông, hồ.'})
    if wg >= 20:
        advices.append({'icon':'🌀','cls':'urgent','title':f'Gió giật rất mạnh — {wg:.0f} m/s',
            'text':'Gia cố nhà cửa, không đậu xe gần cây lớn. Hạn chế xe máy, xe đạp.'})
    elif wg >= 14:
        advices.append({'icon':'💨','cls':'warn','title':f'Gió mạnh — {wg:.0f} m/s',
            'text':'Người cao tuổi, trẻ em tránh ra ngoài. Cẩn thận lái xe trên cầu và đường trống.'})
    elif ws >= 8 and month in [9, 10, 11]:
        advices.append({'icon':'🌬️','cls':'info','title':'Gió mùa Đông Bắc',
            'text':'Mặc áo ấm khi ra ngoài, đặc biệt buổi sáng sớm và tối.'})

    if heavy_rain or rain > 50:
        advices.append({'icon':'☔','cls':'warn','title':f'Mưa to — {rain:.0f} mm',
            'text':'Mang áo mưa. Tránh đường ngập. Không lội qua nước chảy xiết.'})
    elif rain > 10:
        advices.append({'icon':'🌧️','cls':'info','title':f'Mưa vừa — {rain:.0f} mm',
            'text':'Mang ô hoặc áo mưa. Đường trơn, lái xe giảm tốc.'})
    elif rain > 1:
        advices.append({'icon':'🌦️','cls':'info','title':'Mưa nhẹ',
            'text':'Mang theo ô phòng bị.'})

    if heatwave or temp >= 39:
        advices.append({'icon':'🔥','cls':'urgent','title':f'Nắng nóng cực đoan — {temp:.1f}°C',
            'text':'Ở trong nhà 11h–15h. Uống 2–3 lít nước/ngày. SPF50+, mũ rộng vành.'})
    elif temp >= 36:
        advices.append({'icon':'🌡️','cls':'warn','title':f'Nắng nóng — {temp:.1f}°C',
            'text':'Hạn chế ra ngoài 10h–16h. Uống nhiều nước. Chú ý dấu hiệu say nắng.'})
    elif temp >= 32 and month in [5, 6, 7, 8]:
        advices.append({'icon':'☀️','cls':'warn','title':f'Gió Lào — {temp:.1f}°C',
            'text':'Khô nóng. Dưỡng ẩm, tránh ra ngoài lúc trưa. Bảo vệ cây trồng, vật nuôi.'})
    elif temp <= 15:
        advices.append({'icon':'🧥','cls':'info','title':f'Trời lạnh — {temp:.1f}°C',
            'text':'Mặc áo ấm nhiều lớp. Người già, trẻ nhỏ chú ý phòng viêm phổi.'})
    elif temp <= 20 and month in [11, 12, 1, 2]:
        advices.append({'icon':'🌂','cls':'info','title':f'Trời mát lạnh — {temp:.1f}°C',
            'text':'Mặc thêm áo khoác, đặc biệt sáng sớm và tối muộn.'})

    if uv >= 11:
        advices.append({'icon':'☢️','cls':'urgent','title':f'UV cực kỳ nguy hiểm — {uv:.1f}',
            'text':'Nguy cơ bỏng da trong 15 phút. SPF50+, áo dài tay, nón, kính râm chống UV.'})
    elif uv >= 8:
        advices.append({'icon':'🕶️','cls':'warn','title':f'UV rất cao — {uv:.1f}',
            'text':'SPF30+ trước khi ra ngoài 20 phút. Tránh ra ngoài 10h–14h.'})
    elif uv >= 6:
        advices.append({'icon':'🧴','cls':'info','title':f'UV cao — {uv:.1f}',
            'text':'Nhớ bôi kem chống nắng và đội nón.'})

    if hum >= 90 and temp >= 28:
        advices.append({'icon':'😓','cls':'warn','title':'Oi bức — độ ẩm rất cao',
            'text':f'Độ ẩm {hum:.0f}%. Uống Oresol, hạn chế vận động mạnh ngoài trời.'})
    elif hum >= 85 and rain < 5:
        advices.append({'icon':'💦','cls':'info','title':'Độ ẩm cao — dễ nấm mốc',
            'text':'Mở cửa thông gió, dùng máy hút ẩm.'})
    elif hum <= 35 and month in [5, 6, 7]:
        advices.append({'icon':'🏜️','cls':'warn','title':'Không khí khô — Gió Lào',
            'text':'Uống nhiều nước, dưỡng ẩm. Nguy cơ cháy rừng cao.'})

    if vis < 1000:
        advices.append({'icon':'🌫️','cls':'urgent','title':f'Sương mù dày — {vis/1000:.1f} km',
            'text':'Giảm tốc tối đa, bật đèn sương mù. Tàu thuyền không ra khơi.'})
    elif vis < 3000:
        advices.append({'icon':'👁️','cls':'warn','title':f'Tầm nhìn hạn chế — {vis/1000:.1f} km',
            'text':'Bật đèn xe, giữ khoảng cách an toàn.'})

    if pres < 990:
        advices.append({'icon':'📉','cls':'urgent','title':f'Áp suất rất thấp — {pres:.0f} hPa',
            'text':'Áp thấp/bão có thể hình thành. Theo dõi TTDBKTTV Quốc gia.'})
    elif pres < 1000:
        advices.append({'icon':'🌡️','cls':'warn','title':f'Áp suất thấp — {pres:.0f} hPa',
            'text':'Thời tiết xấu có thể xảy ra. Chuẩn bị đồ dùng thiết yếu.'})

    is_good = rain < 5 and ws < 6 and uv < 8 and 20 <= temp <= 32 and not storm and not flood_risk
    if is_good:
        if month in [2, 3, 4]:
            advices.append({'icon':'🌸','cls':'ok','title':'Thời tiết đẹp — Xuân Huế',
                'text':'Thăm Đại Nội, đi bộ ven sông Hương, chụp ảnh hoa mai đào.'})
        elif month in [5, 6, 7, 8]:
            advices.append({'icon':'🏖️','cls':'ok','title':'Ngày hè nắng đẹp',
                'text':'Ra biển Lăng Cô, Thuận An hoặc picnic Bạch Mã. Nhớ kem chống nắng.'})
        else:
            advices.append({'icon':'🌤️','cls':'ok','title':'Thời tiết ổn định',
                'text':'Điều kiện tốt cho hoạt động ngoài trời.'})

    if soil_t >= 38:
        advices.append({'icon':'🌱','cls':'warn','title':'Nhiệt độ đất cao',
            'text':f'Đất {soil_t:.1f}°C. Tưới cây sáng sớm/chiều tối, phủ rơm giữ ẩm.'})
    if rain > 30 and month in [9, 10, 11]:
        advices.append({'icon':'🐄','cls':'info','title':'Chú ý gia súc',
            'text':'Đưa trâu bò, lợn gà vào chuồng trại an toàn.'})
    if rain > 20 and ws >= 6:
        advices.append({'icon':'🚗','cls':'warn','title':'Nguy hiểm giao thông',
            'text':'Mưa + gió lớn. Giảm 30–40% tốc độ, không vượt ẩu.'})
    if wg >= 10 or rain > 20:
        advices.append({'icon':'⛵','cls':'warn','title':'Không ra biển / sông',
            'text':'Sóng to gió lớn, nguy hiểm tàu thuyền và người bơi lội.'})
    elif is_good and uv < 8 and month not in [9, 10, 11]:
        advices.append({'icon':'🐟','cls':'teal','title':'Thích hợp câu cá / dã ngoại',
            'text':'Câu cá Đầm Cầu Hai, dã ngoại Khe Su, đi thuyền sông Hương.'})

    if not advices:
        advices.append({'icon':'📋','cls':'info','title':'Thời tiết bình thường',
            'text':'Không có cảnh báo đặc biệt.'})
    return advices


def _adv_card_html(adv: dict) -> str:
    return f"""
<div class="adv-card adv-{adv['cls']}">
  <div class="adv-icon">{adv['icon']}</div>
  <div class="adv-body">
    <div class="adv-title">{adv['title']}</div>
    <div class="adv-text">{adv['text']}</div>
  </div>
</div>"""


def render_advice_section(df_pred: pd.DataFrame):
    st.markdown('<p class="section-title">💡 Lời khuyên theo ngày dự báo</p>',
                unsafe_allow_html=True)

    temp_mean  = df_pred['temperature'].mean()  if 'temperature'   in df_pred.columns else 25
    temp_max   = df_pred['temperature'].max()   if 'temperature'   in df_pred.columns else 25
    total_rain = df_pred['precipitation'].sum() if 'precipitation' in df_pred.columns else 0
    max_rain   = df_pred['precipitation'].max() if 'precipitation' in df_pred.columns else 0
    max_uv     = df_pred['uv_index'].max()      if 'uv_index'      in df_pred.columns else 0
    max_wind   = df_pred['wind_gust'].max()     if 'wind_gust'     in df_pred.columns else 0
    alert_cols = ['storm','heavy_rain','heatwave','lightning','flood_risk']
    n_alert    = int(df_pred[alert_cols].any(axis=1).sum()) \
                 if all(c in df_pred.columns for c in alert_cols) else 0

    if n_alert >= 3:   summary_note = "⚠️ Nhiều ngày cảnh báo nghiêm trọng"
    elif n_alert > 0:  summary_note = f"📌 Có {n_alert} ngày cảnh báo"
    elif total_rain > 200: summary_note = "🌧️ Kỳ mưa nhiều — chuẩn bị phòng lụt"
    elif temp_max >= 38:   summary_note = "🌡️ Đợt nắng nóng — bảo vệ sức khỏe"
    else:                  summary_note = "✅ Thời tiết ổn định trong kỳ dự báo"

    st.markdown(f"""
<div class="adv-summary">
  <h4>🗓️ Tổng hợp {len(df_pred)} ngày dự báo &nbsp;·&nbsp; {summary_note}</h4>
  <div class="adv-summary-grid">
    <div class="adv-stat"><b>{temp_mean:.1f}°C</b>Nhiệt độ TB</div>
    <div class="adv-stat"><b>{temp_max:.1f}°C</b>Nhiệt độ cao nhất</div>
    <div class="adv-stat"><b>{total_rain:.0f} mm</b>Tổng lượng mưa</div>
    <div class="adv-stat"><b>{max_rain:.0f} mm</b>Mưa ngày cao nhất</div>
    <div class="adv-stat"><b>{max_uv:.1f}</b>UV index cao nhất</div>
    <div class="adv-stat"><b>{max_wind:.1f} m/s</b>Gió giật cao nhất</div>
    <div class="adv-stat"><b>{n_alert} ngày</b>Có cảnh báo</div>
  </div>
</div>""", unsafe_allow_html=True)

    import datetime as _dt
    weekday_vn = ['Thứ 2','Thứ 3','Thứ 4','Thứ 5','Thứ 6','Thứ 7','Chủ nhật']

    for _, row in df_pred.iterrows():
        row_dict = row.to_dict()
        advices  = _get_advice_for_day(row_dict)
        dt_raw   = str(row_dict.get('datetime', ''))[:10]
        try:
            dto     = _dt.date.fromisoformat(dt_raw)
            day_lbl = f"{weekday_vn[dto.weekday()]} · {dto.strftime('%d/%m/%Y')}"
        except Exception:
            day_lbl = dt_raw

        temp_d      = float(row_dict.get('temperature', 0) or 0)
        rain_d      = float(row_dict.get('precipitation', 0) or 0)
        cond, icon_w = map_weather_code(row_dict.get('weather_code', 1))
        has_urgent  = any(a['cls'] == 'urgent' for a in advices)
        has_warn    = any(a['cls'] == 'warn'   for a in advices)
        hdr_color   = '#be123c' if has_urgent else ('#b45309' if has_warn else '#1e3a5f')

        st.markdown(f"""
<div class="adv-day-header" style="color:{hdr_color}">
  {icon_w}&nbsp;<b>{day_lbl}</b>
  &nbsp;·&nbsp; {temp_d:.1f}°C &nbsp;·&nbsp; {cond} &nbsp;·&nbsp;
  🌧️ {rain_d:.1f} mm
  {'&nbsp;<span style="background:#be123c;color:#fff;border-radius:6px;padding:1px 8px;font-size:.72rem">⚠️ Cảnh báo</span>' if has_urgent else ''}
  {'&nbsp;<span style="background:#b45309;color:#fff;border-radius:6px;padding:1px 8px;font-size:.72rem">⚠️ Chú ý</span>' if (has_warn and not has_urgent) else ''}
</div>
<div class="adv-grid">{"".join(_adv_card_html(a) for a in advices)}</div>
""", unsafe_allow_html=True)


# ─── PLOTS ───────────────────────────────────────────────────────────────────

def plot_forecast_comparison(df_pred, df_actual=None, title=""):
    tgt_cols = [c for c in MODEL_TARGETS if c in df_pred.columns]
    n = len(tgt_cols); ncols = 2; nrows = (n + 1) // ncols
    fig = make_subplots(rows=nrows, cols=ncols,
        subplot_titles=[f"{c} [{UNIT_MAP.get(c,'')}]" for c in tgt_cols],
        vertical_spacing=0.08, horizontal_spacing=0.08)
    dates = df_pred['datetime']
    for i, col in enumerate(tgt_cols):
        r = i // ncols + 1; c = i % ncols + 1; sl = (i == 0)
        if col == 'precipitation':
            fig.add_trace(go.Bar(x=dates, y=df_pred[col], name='AI',
                marker_color='#e74c3c', opacity=0.8, showlegend=sl, legendgroup='ai'), row=r, col=c)
        else:
            fig.add_trace(go.Scatter(x=dates, y=df_pred[col], mode='lines+markers',
                name='AI', line=dict(color='#e74c3c', width=2),
                marker=dict(size=4), showlegend=sl, legendgroup='ai'), row=r, col=c)
        if df_actual is not None and col in df_actual.columns:
            df_a = df_actual[df_actual['datetime'].isin(dates)]
            if len(df_a) > 0:
                if col == 'precipitation':
                    fig.add_trace(go.Bar(x=df_a['datetime'], y=df_a[col],
                        name='Thực tế API', marker_color='#27ae60', opacity=0.55,
                        showlegend=sl, legendgroup='api'), row=r, col=c)
                else:
                    fig.add_trace(go.Scatter(x=df_a['datetime'], y=df_a[col],
                        mode='lines+markers', name='Thực tế API',
                        line=dict(color='#27ae60', width=2, dash='dash'),
                        marker=dict(size=4, symbol='square'),
                        showlegend=sl, legendgroup='api'), row=r, col=c)
    for j in range(n, nrows * ncols):
        fig.update_xaxes(visible=False, row=j//ncols+1, col=j%ncols+1)
        fig.update_yaxes(visible=False, row=j//ncols+1, col=j%ncols+1)
    fig.update_layout(height=max(350, nrows*260), template='plotly_white',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='right', x=1),
        title=dict(text=title, font=dict(size=14, color='#1565c0')) if title else None,
        margin=dict(t=80 if title else 40))
    return fig


def plot_overview_5panel(df_pred, df_actual=None, title_suffix=""):
    """Biểu đồ tổng quan 5 panel: nhiệt độ, mưa + XS mưa, gió, UV, XS mưa riêng."""
    fig = make_subplots(rows=5, cols=1,
        subplot_titles=(
            "🌡️ Nhiệt độ (°C)",
            "🌧️ Lượng mưa (mm)",
            "🌂 Xác suất mưa (%)",
            "💨 Tốc độ gió (m/s)",
            "☀️ UV Index",
        ),
        vertical_spacing=0.06, shared_xaxes=True)
    dates = df_pred['datetime']

    # ── Panel 1: Nhiệt độ ─────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=dates, y=df_pred['temperature'], mode='lines+markers',
        name='Nhiệt độ AI', line=dict(color='#e74c3c', width=2.5), marker=dict(size=5)), row=1, col=1)
    if df_actual is not None and 'temperature' in df_actual.columns:
        df_a = df_actual[df_actual['datetime'].isin(dates)]
        if len(df_a) > 0:
            fig.add_trace(go.Scatter(x=df_a['datetime'], y=df_a['temperature'],
                mode='lines+markers', name='Nhiệt độ API',
                line=dict(color='#c0392b', width=1.8, dash='dash'),
                marker=dict(size=4, symbol='square')), row=1, col=1)

    # ── Panel 2: Lượng mưa ───────────────────────────────────────────────────
    if 'precipitation' in df_pred.columns:
        fig.add_trace(go.Bar(x=dates, y=df_pred['precipitation'],
            name='Mưa AI (mm)', marker_color='#3498db', opacity=0.8), row=2, col=1)
        if df_actual is not None and 'precipitation' in df_actual.columns:
            df_a = df_actual[df_actual['datetime'].isin(dates)]
            if len(df_a) > 0:
                fig.add_trace(go.Bar(x=df_a['datetime'], y=df_a['precipitation'],
                    name='Mưa API (mm)', marker_color='#1a5276', opacity=0.5), row=2, col=1)

    # ── Panel 3: Xác suất mưa ────────────────────────────────────────────────
    if 'precipitation_probability' in df_pred.columns:
        pp_vals = df_pred['precipitation_probability'].fillna(0)
        # Vùng màu theo ngưỡng: xanh<30, vàng 30-60, đỏ>60
        colors_pp = ['#27ae60' if v < 30 else ('#f39c12' if v < 60 else '#e74c3c')
                     for v in pp_vals]
        fig.add_trace(go.Bar(x=dates, y=pp_vals, name='XS mưa AI (%)',
            marker_color=colors_pp, opacity=0.85), row=3, col=1)
        # Đường 50% threshold
        fig.add_hline(y=50, line_dash='dash', line_color='#888', line_width=1, row=3, col=1)
        if df_actual is not None and 'precipitation_probability' in df_actual.columns:
            df_a = df_actual[df_actual['datetime'].isin(dates)]
            if len(df_a) > 0:
                fig.add_trace(go.Scatter(x=df_a['datetime'], y=df_a['precipitation_probability'],
                    mode='lines+markers', name='XS mưa API (%)',
                    line=dict(color='#8e44ad', width=1.8, dash='dot'),
                    marker=dict(size=4, symbol='diamond')), row=3, col=1)

    # ── Panel 4: Gió ──────────────────────────────────────────────────────────
    if 'wind_speed' in df_pred.columns:
        fig.add_trace(go.Scatter(x=dates, y=df_pred['wind_speed'], mode='lines+markers',
            name='Gió AI (m/s)', line=dict(color='#27ae60', width=2.5),
            marker=dict(size=5, symbol='triangle-up')), row=4, col=1)
        if 'wind_gust' in df_pred.columns:
            fig.add_trace(go.Scatter(x=dates, y=df_pred['wind_gust'], mode='lines',
                name='Giật AI (m/s)', line=dict(color='#1e8449', width=1.5, dash='dash')), row=4, col=1)
        if df_actual is not None and 'wind_speed' in df_actual.columns:
            df_a = df_actual[df_actual['datetime'].isin(dates)]
            if len(df_a) > 0:
                fig.add_trace(go.Scatter(x=df_a['datetime'], y=df_a['wind_speed'],
                    mode='lines+markers', name='Gió API (m/s)',
                    line=dict(color='#196f3d', width=1.8, dash='dash'),
                    marker=dict(size=4, symbol='triangle-down')), row=4, col=1)

    # ── Panel 5: UV ───────────────────────────────────────────────────────────
    if 'uv_index' in df_pred.columns:
        uv_vals = df_pred['uv_index'].fillna(0)
        fig.add_trace(go.Bar(x=dates, y=uv_vals, name='UV AI',
            marker=dict(color=uv_vals,
                colorscale=[[0,'#ffffb2'],[0.3,'#fecc5c'],[0.6,'#fd8d3c'],[0.8,'#e31a1c'],[1,'#800026']],
                showscale=False), opacity=0.9), row=5, col=1)

    start_s = dates.iloc[0].strftime('%d/%m/%Y') if len(dates) else ''
    end_s   = dates.iloc[-1].strftime('%d/%m/%Y') if len(dates) else ''
    fig.update_layout(height=1100, template='plotly_white', hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='right', x=1, font=dict(size=10)),
        title=dict(text=f"Dự báo Thời tiết Huế — {start_s} → {end_s}{title_suffix}",
                   font=dict(size=14, color='#1565c0')))
    fig.update_yaxes(title_text="°C",  row=1, col=1)
    fig.update_yaxes(title_text="mm",  row=2, col=1)
    fig.update_yaxes(title_text="%",   row=3, col=1, range=[0, 105])
    fig.update_yaxes(title_text="m/s", row=4, col=1)
    fig.update_yaxes(title_text="UV",  row=5, col=1, range=[0, 14])
    return fig


def plot_metrics_bar(mpt):
    cols  = list(mpt.keys())
    rmses = [mpt[c].get('rmse', 0) for c in cols]
    maes  = [mpt[c].get('mae',  0) for c in cols]
    fig   = go.Figure()
    fig.add_trace(go.Bar(x=cols, y=rmses, name='RMSE', marker_color='#e74c3c', opacity=0.85))
    fig.add_trace(go.Bar(x=cols, y=maes,  name='MAE',  marker_color='#3498db', opacity=0.85))
    fig.update_layout(barmode='group', height=360, template='plotly_white',
        title=dict(text='RMSE & MAE theo từng biến output', font=dict(size=13, color='#1565c0')),
        xaxis_tickangle=-25, legend=dict(orientation='h', y=1.05, x=1, xanchor='right'))
    return fig


def plot_r2_bar(mpt):
    cols   = list(mpt.keys())
    r2s    = [mpt[c].get('r2', 0) for c in cols]
    colors = ['#27ae60' if v > 0 else '#e74c3c' for v in r2s]
    fig    = go.Figure(go.Bar(x=cols, y=r2s, marker_color=colors, opacity=0.85,
                               text=[f"{v:.3f}" for v in r2s], textposition='outside'))
    fig.add_hline(y=0, line_dash='dash', line_color='#888', line_width=1)
    fig.update_layout(height=320, template='plotly_white',
        title=dict(text='R² Score theo từng biến (> 0 là tốt)', font=dict(size=13, color='#1565c0')),
        xaxis_tickangle=-25, yaxis_range=[min(-0.5, min(r2s) - 0.1), 1.15])
    return fig


# ─── DIAGNOSTICS PANEL — đồng bộ với evaluate_with_baselines.py mới ─────────

def render_diagnostics_panel():
    """
    Đọc evaluation_report JSON từ evaluate_with_baselines.py (cấu trúc mới):
      report['targets'][target]['regression']       → RMSE, MAE, Bias, R2, MAPE
      report['targets'][target]['classification']   → accuracy, precision, recall, f1, CM
      report['targets'][target]['roc_auc']          → auc
      report['targets'][target]['walk_forward_cv']  → folds, avg_*
      report['targets'][target]['model_vs_baseline'] → uplift_*
      report['targets'][target]['baselines']        → persistence/climatology/regression
    """
    with st.expander("🔍 Diagnostics — Evaluation Report & Feature Info", expanded=False):

        # ── Tìm file evaluation_report mới nhất ──────────────────────────────
        _report_files = []
        if os.path.exists(OUT_DIR):
            _report_files = sorted([
                f for f in os.listdir(OUT_DIR)
                if f.startswith('evaluation_report') and f.endswith('.json')
            ], reverse=True)

        if _report_files:
            try:
                with open(os.path.join(OUT_DIR, _report_files[0]), 'r', encoding='utf-8') as _f:
                    _rpt = json.load(_f)

                # ── Xác định cấu trúc: mới (targets dict) hay cũ (baselines flat) ──
                _has_new_format = 'targets' in _rpt

                if _has_new_format:
                    # ── CẤU TRÚC MỚI: evaluate_with_baselines.py v2 ──────────
                    st.markdown("#### 📊 Regression Metrics (RMSE · MAE · Bias · R²)")
                    _targets_data = _rpt.get('targets', {})

                    # Bảng tổng hợp tất cả targets
                    _reg_rows = []
                    for _tgt, _tdata in _targets_data.items():
                        _model_reg = _tdata.get('regression', {})
                        _persist   = _tdata.get('baselines', {}).get('persistence', {}).get('regression', {})
                        _clim      = _tdata.get('baselines', {}).get('climatology', {}).get('regression', {})
                        _uplift    = _tdata.get('model_vs_baseline', {})

                        def _fmt(v): return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
                        _reg_rows.append({
                            'Target'          : _tgt,
                            'Model RMSE'      : _fmt(_model_reg.get('RMSE', '-')),
                            'Model MAE'       : _fmt(_model_reg.get('MAE', '-')),
                            'Model Bias'      : _fmt(_model_reg.get('Bias', '-')),
                            'Model R²'        : _fmt(_model_reg.get('R2', '-')),
                            'Persist RMSE'    : _fmt(_persist.get('RMSE', '-')),
                            'Clim RMSE'       : _fmt(_clim.get('RMSE', '-')),
                            'Uplift (Persist)': _fmt(_uplift.get('uplift_vs_persistence_rmse', '-')),
                        })
                    if _reg_rows:
                        st.dataframe(pd.DataFrame(_reg_rows).set_index('Target'),
                                     use_container_width=True)

                    # ── Classification metrics (precipitation) ────────────────
                    _precip_data = _targets_data.get('precipitation', {})
                    _cls = _precip_data.get('classification', {})
                    _roc = _precip_data.get('roc_auc', {})
                    if _cls and 'f1' in _cls:
                        st.markdown("#### 🌧️ Classification Metrics — Rain (precipitation ≥ 0.1 mm)")
                        _thresh = _cls.get('threshold', 0.1)
                        c1c, c2c, c3c, c4c = st.columns(4)
                        c1c.metric("Accuracy",  f"{_cls.get('accuracy', 0):.4f}")
                        c2c.metric("Precision", f"{_cls.get('precision', 0):.4f}")
                        c3c.metric("Recall",    f"{_cls.get('recall', 0):.4f}")
                        c4c.metric("F1 Score",  f"{_cls.get('f1', 0):.4f}")

                        # AUC
                        if _roc and _roc.get('auc'):
                            st.metric("ROC AUC", f"{_roc['auc']:.4f}")

                        # Confusion matrix
                        _cm = _cls.get('confusion_matrix')
                        if _cm:
                            st.markdown(f"**Confusion Matrix** (threshold={_thresh} mm)")
                            _cm_arr = np.array(_cm)
                            _cm_df  = pd.DataFrame(
                                _cm_arr,
                                index=['Actual: No Rain', 'Actual: Rain'],
                                columns=['Pred: No Rain', 'Pred: Rain']
                            )
                            st.dataframe(_cm_df, use_container_width=False)
                            # TP TN FP FN
                            _tp = _cls.get('TP', 0); _tn = _cls.get('TN', 0)
                            _fp = _cls.get('FP', 0); _fn = _cls.get('FN', 0)
                            st.caption(f"TP={_tp}  TN={_tn}  FP={_fp}  FN={_fn} "
                                       f"| n_positive={_cls.get('n_positive',0)} "
                                       f"n_negative={_cls.get('n_negative',0)}")

                    # ── Walk-forward CV ───────────────────────────────────────
                    st.markdown("#### 📈 Walk-Forward CV Summary")
                    _cv_rows = []
                    for _tgt, _tdata in _targets_data.items():
                        _cv = _tdata.get('walk_forward_cv', {})
                        if _cv:
                            _cv_rows.append({
                                'Target'           : _tgt,
                                'Avg Persist RMSE' : _cv.get('avg_persistence_rmse', '-'),
                                'Avg Clim RMSE'    : _cv.get('avg_climatology_rmse', '-'),
                                'Avg Persist Bias' : _cv.get('avg_persistence_bias', '-'),
                                'N Folds'          : len(_cv.get('folds', [])),
                            })
                    if _cv_rows:
                        st.dataframe(pd.DataFrame(_cv_rows).set_index('Target'),
                                     use_container_width=True)

                else:
                    # ── CẤU TRÚC CŨ: evaluate_with_baselines.py v1 ──────────
                    st.markdown("#### 📊 Baseline vs Model (cấu trúc cũ)")
                    _bsl = _rpt.get('baselines', {})
                    _mdl = _rpt.get('model_vs_baseline', {})
                    _rows = []
                    for _name, _data in [
                        ('Persistence', _bsl.get('persistence_test', {})),
                        ('Climatology', _bsl.get('climatology_test', {})),
                        ('CNN-LSTM',    _mdl.get('model', {})),
                    ]:
                        if _data:
                            _rows.append({
                                'Model': _name, 'RMSE': _data.get('RMSE', '-'),
                                'MAE':  _data.get('MAE', '-'), 'R²': _data.get('R2', '-'),
                            })
                    if _rows:
                        st.dataframe(pd.DataFrame(_rows).set_index('Model'),
                                     use_container_width=True)
                    _uplift = _mdl.get('uplift_vs_persistence_rmse')
                    if _uplift is not None:
                        st.markdown(f"**Uplift vs Persistence RMSE:** `{_uplift:+.4f}`")

                    _cv = _rpt.get('walk_forward_cv', {})
                    if _cv.get('avg_persistence_rmse'):
                        c1d, c2d = st.columns(2)
                        c1d.metric("CV Avg Persistence RMSE", f"{_cv['avg_persistence_rmse']:.4f}")
                        c2d.metric("CV Avg Climatology RMSE",  f"{_cv['avg_climatology_rmse']:.4f}")

                st.caption(f"📄 {_report_files[0]} | "
                           f"Data: {_rpt.get('data_range', '')} | "
                           f"Split: {_rpt.get('split_method', 'chronological')}")

            except Exception as _e:
                st.warning(f"Không đọc được báo cáo: {_e}")
                st.code(traceback.format_exc())
        else:
            st.info("Chưa có báo cáo đánh giá.\n\n"
                    "Chạy: `python evaluate_with_baselines.py --all-targets`")

        # ── Uncertainty (MC Dropout) ──────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🎯 Uncertainty — MC Dropout")
        _found_unc = False
        for _pp in [os.path.join(MODEL_DIR, 'next_month_forecast.pkl'),
                    os.path.join(MODEL_DIR, 'future_forecast_today.pkl')]:
            if os.path.exists(_pp):
                try:
                    _pd2 = joblib.load(_pp)
                    col1u, col2u, col3u = st.columns(3)
                    col1u.write(f"**Pipeline:** `{_pd2.get('pipeline', 'N/A')}`")
                    col2u.write(f"**MC Dropout:** {'✅ Bật' if _pd2.get('has_uncertainty') else '❌ Tắt'}")
                    col3u.write(f"**Forecast từ:** `{_pd2.get('forecast_from_date', _pd2.get('last_known_date',''))}`")
                    st.caption(f"Tạo lúc: {_pd2.get('forecast_timestamp','')} | "
                               f"Input: {_pd2.get('n_input_features','?')} biến | "
                               f"Output: {_pd2.get('n_output_targets','?')} biến")
                    _found_unc = True
                    break
                except Exception:
                    pass
        if not _found_unc:
            st.write("Chưa có forecast pkl. Chạy dự báo để xem.")

        # ── Top Features ──────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🏅 Features (từ kết quả training)")
        _mr_path  = os.path.join(MODEL_DIR, 'multi_results.json')
        _lv_path  = os.path.join(MODEL_DIR, 'live_multi_results.json')
        _feat_pkl = os.path.join(MODEL_DIR, 'feature_cols_pipeline.pkl')

        _loaded_mr = None
        for _p in [_lv_path, _mr_path]:
            if os.path.exists(_p):
                try:
                    with open(_p, 'r', encoding='utf-8') as _f3:
                        _loaded_mr = json.load(_f3)
                    break
                except Exception:
                    pass

        if _loaded_mr:
            _feats = _loaded_mr.get('feature_cols', [])
            _tgts  = _loaded_mr.get('target_cols', [])
            st.write(f"**Input:** {len(_feats)} biến | **Output:** {len(_tgts)} biến")
            if _feats:
                _tag_html = "".join(
                    f'<span style="background:#dbeafe;color:#1d4ed8;border-radius:6px;'
                    f'padding:2px 8px;font-size:.75rem;margin:2px 3px;display:inline-block">{c}</span>'
                    for c in _feats[:22])
                st.markdown(_tag_html, unsafe_allow_html=True)
            if _tgts:
                st.markdown(f"**Targets ({len(_tgts)}):** " +
                            " · ".join(f"`{t}`" for t in _tgts))
        elif os.path.exists(_feat_pkl):
            _pipe_feats = joblib.load(_feat_pkl)
            st.write(f"**Pipeline features:** {len(_pipe_feats)} cols")
            _tag_html2 = "".join(
                f'<span style="background:#d1fae5;color:#065f46;border-radius:6px;'
                f'padding:2px 8px;font-size:.75rem;margin:2px 3px;display:inline-block">{c}</span>'
                for c in _pipe_feats[:10])
            st.markdown(_tag_html2, unsafe_allow_html=True)
        else:
            st.info("Chưa có feature info. Chạy `python train_monthly.py` trước.")


# ─── APP LAYOUT ──────────────────────────────────────────────────────────────

st.markdown('<div class="main-header">🌤️ DỰ BÁO THỜI TIẾT HUẾ</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">CNN 1D + LSTM · 22 biến input · 7 biến output · '
            'Lời khuyên thông minh theo ngày · HUTECH 2026</div>', unsafe_allow_html=True)

multi_res = load_multi_model()

with st.sidebar:
    st.title("⚙️ Điều hướng")
    menu = st.radio("", [
        "🏠 Trang chủ",
        "📊 Dự báo CSV",
        "🔮 Dự báo Tương lai",
        "📈 Metrics & Đánh giá",
        "ℹ️ Hướng dẫn",
    ], label_visibility="collapsed")
    st.markdown("---")
    if multi_res['model']:
        n_in  = len(multi_res['feat_cols']) if multi_res['feat_cols'] else '?'
        n_out = len(multi_res['tgt_cols'])  if multi_res['tgt_cols']  else '?'
        st.success(f"✅ Model: `{multi_res['name']}`\n{n_in} input → {n_out} output")
    else:
        st.error("❌ Chưa có model")
        st.caption("Chạy `python train_monthly.py`")

    mr_path = os.path.join(MODEL_DIR, 'multi_results.json')
    if os.path.exists(mr_path):
        with open(mr_path, 'r', encoding='utf-8') as f:
            _mr = json.load(f)
        st.markdown("---")
        st.caption(f"📅 Trained: {str(_mr.get('training_date',''))[:10]}")
        st.caption(f"📊 Data: {_mr.get('data_range','')}")


# ═══════════════════════════════════════════════════════════════
#  TRANG CHỦ
# ═══════════════════════════════════════════════════════════════
if menu == "🏠 Trang chủ":
    st.markdown('<p class="section-title">Tổng quan dự án</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
<div class="info-box">
<b>📦 Kiến trúc Model</b><br>
• CNN 1D + LSTM (Multi-Output)<br>
• TensorFlow / Keras · Optimizer: Adam<br>
• Dữ liệu: 2015-01-01 → 2025-01-01<br>
• Split: 70% train / 15% val / 15% test<br>
• SEQ_LEN: 30 ngày
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class="success-box">
<b>✨ Tính năng chính</b><br>
• <b>22 biến input → 7 biến output</b> (đồng bộ CSV + Tương lai)<br>
• Dự báo tối đa 90 ngày, bắt đầu đúng từ TODAY+1<br>
• 💡 <b>Lời khuyên thông minh theo ngày</b><br>
• Evaluation đầy đủ: RMSE, MAE, Bias, F1, ROC/AUC, CV<br>
• So sánh AI vs API thực tế từng biến<br>
• MC Dropout uncertainty (95% CI)
</div>""", unsafe_allow_html=True)

    mr_path = os.path.join(MODEL_DIR, 'multi_results.json')
    if os.path.exists(mr_path):
        with open(mr_path, 'r', encoding='utf-8') as f:
            mr = json.load(f)
        st.markdown('<p class="section-title">Kết quả Training gần nhất</p>', unsafe_allow_html=True)
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Model",   mr.get('model_type', 'N/A'))
        i2.metric("Epochs",  mr.get('epochs_trained', 'N/A'))
        i3.metric("Seq len", mr.get('seq_len', SEQ_LEN))
        i4.metric("Train/Val/Test", f"70% / 15% / {int(mr.get('test_ratio',0.15)*100)}%")
        mpt = mr.get('metrics_per_target', {})
        if mpt:
            st.markdown('<p class="section-title">Metrics Test Set (15%)</p>', unsafe_allow_html=True)
            rows = []
            for col, m in mpt.items():
                r2 = m.get('r2', 0)
                rows.append({'Biến': col, 'Unit': UNIT_MAP.get(col,''),
                             'RMSE': round(m.get('rmse',0),3), 'MAE': round(m.get('mae',0),3),
                             'R²': round(r2,3), 'Đánh giá': '✅ OK' if r2 > 0 else '⚠️ CHECK'})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("⚠️ Chưa có kết quả training. Chạy: `python train_monthly.py`")

    st.markdown('<p class="section-title">Trạng thái file dữ liệu</p>', unsafe_allow_html=True)
    fx1, fx2, fx3 = st.columns(3)
    with fx1:
        if os.path.exists(HOURLY_CSV):
            st.success("✅ CSV gốc hourly")
        else:
            st.error(f"❌ Thiếu `{HOURLY_CSV}`")
    with fx2:
        if os.path.exists(CSV_PATH):
            df_d    = pd.read_csv(CSV_PATH, nrows=1)
            missing = [c for c in MODEL_FEATURES if c not in df_d.columns]
            if not missing:
                st.success("✅ CSV daily (22 biến)")
            else:
                st.warning(f"⚠️ CSV daily thiếu: {missing}")
        else:
            st.error("❌ Thiếu CSV daily (chạy data_merge_api.py)")
    with fx3:
        if os.path.exists(LIVE_CSV):
            st.success("✅ Live CSV")
        else:
            st.info("ℹ️ Chưa có Live CSV")

    st.markdown("---")
    render_diagnostics_panel()


# ═══════════════════════════════════════════════════════════════
#  DỰ BÁO CSV
# ═══════════════════════════════════════════════════════════════
elif menu == "📊 Dự báo CSV":
    st.title("📊 Dự báo CSV sau 2025-01-01")

    if not multi_res['model']:
        st.error("❌ Chưa có model!")
        st.markdown("""<div class="warning-box"><b>Cần chạy trước:</b><br>
<pre>python data_merge_api.py\npython train_monthly.py</pre></div>""", unsafe_allow_html=True)
        st.stop()
    if not os.path.exists(CSV_PATH):
        st.error(f"❌ Không tìm thấy `{CSV_PATH}`. Chạy `python data_merge_api.py`.")
        st.stop()

    mr_path = os.path.join(MODEL_DIR, 'multi_results.json')
    if os.path.exists(mr_path):
        with open(mr_path, 'r', encoding='utf-8') as f:
            mr = json.load(f)
        with st.expander("📊 Metrics đánh giá — Test set 15%", expanded=False):
            mpt = mr.get('metrics_per_target', {})
            if mpt:
                rows = [{'Biến': c, 'RMSE': round(m.get('rmse',0),3),
                         'MAE': round(m.get('mae',0),3), 'R²': round(m.get('r2',0),3),
                         'OK?': '✅' if m.get('r2',0) > 0 else '⚠️'} for c, m in mpt.items()]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(f"Trained: {str(mr.get('training_date',''))[:10]} | {mr.get('data_range','')}")

    n_feat_model = len(multi_res['feat_cols']) if multi_res['feat_cols'] else '?'
    st.markdown(f"""
<div class="info-box">
<b>Khoảng train/test:</b> <code>{TRAIN_START}</code> → <code>{TRAIN_END}</code><br>
<b>Dự báo từ:</b> <code>{FORECAST_START}</code> trở đi<br>
<b>Model input:</b> <code>{n_feat_model} biến</code> | <b>Output:</b> <code>7 biến</code><br>
<b>So sánh:</b> AI dự báo vs Open-Meteo Archive API
</div>""", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        n_days = st.slider("📅 Số ngày dự báo (từ CSV):", 1, 90, 14, step=1, key="csv_days")
    with col_b:
        view_mode = st.radio("Xem kết quả:", ["📊 Biểu đồ + Bảng", "🃏 Weather Cards"],
                             horizontal=True)

    forecast_end = FORECAST_START + timedelta(days=n_days - 1)
    st.info(f"📅 Dự báo: **{FORECAST_START}** → **{forecast_end}** ({n_days} ngày)")

    if st.button("🚀 Chạy Dự báo", type="primary", use_container_width=True):
        with st.spinner("⏳ Đang xử lý..."):
            try:
                df_seed = load_model_data(CSV_PATH)
                for col in multi_res['feat_cols']:
                    if col not in df_seed.columns:
                        df_seed[col] = 0.0
                last_date = df_seed['datetime'].iloc[-1]
                st.success(f"✅ Seed data: **{last_date.date()}** ({len(df_seed):,} ngày, "
                           f"{len(multi_res['feat_cols'])} biến input)")

                df_pred = recursive_forecast(multi_res, df_seed, n_days)
                st.success(f"✅ Đã dự báo {n_days} ngày! ({len(multi_res['tgt_cols'])} biến output)")

                df_actual = None
                s_str   = FORECAST_START.strftime('%Y-%m-%d')
                e_str   = forecast_end.strftime('%Y-%m-%d')
                arc_lim = (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')
                if e_str <= arc_lim:
                    with st.spinner("📡 Lấy dữ liệu thực tế từ API..."):
                        try:
                            df_actual = fetch_enriched_daily(LAT, LON, s_str, e_str)
                            df_actual['datetime'] = pd.to_datetime(df_actual['datetime'])
                            st.success(f"✅ API thực tế: {len(df_actual)} ngày")
                        except OpenMeteoError as e:
                            st.warning(f"⚠️ Không lấy được API: {e}")
                else:
                    st.info("ℹ️ Khoảng dự báo là tương lai — không có dữ liệu API thực tế")

                st.markdown("---")
                st.markdown(f"### Kết quả dự báo — {n_days} ngày sau {TRAIN_END}")

                if view_mode == "🃏 Weather Cards":
                    for i in range(0, len(df_pred), 3):
                        sl   = df_pred.iloc[i:i+3]
                        cols = st.columns(len(sl))
                        for cu, (_, row) in zip(cols, sl.iterrows()):
                            with cu:
                                st.markdown(render_weather_card(row.to_dict()), unsafe_allow_html=True)
                else:
                    disp    = ['datetime'] + [c for c in MODEL_TARGETS if c in df_pred.columns]
                    # Đảm bảo precipitation_probability hiển thị dù không trong MODEL_TARGETS cũ
                    if 'precipitation_probability' not in disp and 'precipitation_probability' in df_pred.columns:
                        prec_idx = disp.index('precipitation') + 1 if 'precipitation' in disp else len(disp)
                        disp.insert(prec_idx, 'precipitation_probability')
                    df_show = df_pred[disp].copy()
                    df_show['datetime'] = df_show['datetime'].dt.strftime('%Y-%m-%d')
                    for c in df_show.select_dtypes(include=[float]).columns:
                        df_show[c] = df_show[c].round(1)
                    rename = {'datetime':'Ngày','temperature':'Nhiệt độ (°C)',
                              'precipitation':'Mưa (mm)',
                              'precipitation_probability':'XS mưa (%)',
                              'wind_speed':'Gió (m/s)',
                              'wind_direction':'Hướng (°)','wind_gust':'Giật (m/s)','uv_index':'UV'}
                    st.dataframe(df_show.rename(columns=rename), use_container_width=True, hide_index=True)

                st.markdown('<p class="section-title">Biểu đồ tổng quan (5 panel)</p>', unsafe_allow_html=True)
                st.plotly_chart(plot_overview_5panel(df_pred, df_actual,
                    f" | {FORECAST_START} → {forecast_end}"), use_container_width=True)

                st.markdown('<p class="section-title">Biểu đồ chi tiết từng biến (AI vs API)</p>', unsafe_allow_html=True)
                st.plotly_chart(plot_forecast_comparison(df_pred, df_actual,
                    f"So sánh AI vs API — {FORECAST_START} → {forecast_end}"), use_container_width=True)

                if df_actual is not None:
                    st.markdown('<p class="section-title">So sánh RMSE/MAE/Bias AI vs API</p>', unsafe_allow_html=True)
                    st.markdown("""<div class="warning-box">
<b>⚠️ Lưu ý:</b> Recursive Forecast tích lũy sai số — R² âm là bình thường khi dự báo nhiều ngày.
</div>""", unsafe_allow_html=True)
                    compare_rows = []
                    pred_dates_str   = df_pred['datetime'].dt.strftime('%Y-%m-%d')
                    actual_dates_str = pd.to_datetime(df_actual['datetime']).dt.strftime('%Y-%m-%d')
                    for col in MODEL_TARGETS:
                        if col not in df_pred.columns or col not in df_actual.columns:
                            continue
                        try:
                            mask_d = actual_dates_str.isin(pred_dates_str)
                            df_a   = df_actual[mask_d].copy()
                            if len(df_a) < 2: continue
                            df_a['_d'] = actual_dates_str[mask_d].values
                            df_p       = df_pred.copy(); df_p['_d'] = pred_dates_str.values
                            merged = df_p[['_d', col]].merge(
                                df_a[['_d', col]].rename(columns={col: col+'_api'}), on='_d', how='inner')
                            if len(merged) < 2: continue
                            ai_v = pd.to_numeric(merged[col],         errors='coerce').values.astype(np.float64)
                            ap_v = pd.to_numeric(merged[col+'_api'],  errors='coerce').values.astype(np.float64)
                            mask = np.isfinite(ai_v) & np.isfinite(ap_v)
                            if mask.sum() < 2: continue
                            rmse = float(np.sqrt(mean_squared_error(ap_v[mask], ai_v[mask])))
                            mae  = float(mean_absolute_error(ap_v[mask], ai_v[mask]))
                            bias = float(np.mean(ai_v[mask] - ap_v[mask]))
                            try:   r2 = float(r2_score(ap_v[mask], ai_v[mask]))
                            except: r2 = 0.0
                            tag = '✅ Tốt' if r2 > 0 else ('🔵 Tích lũy sai số' if r2 > -3 else '🔴 Sai số lớn')
                            compare_rows.append({'Biến': col, 'Unit': UNIT_MAP.get(col,''),
                                'RMSE': round(rmse,3), 'MAE': round(mae,3),
                                'Bias': round(bias,3), 'R²': round(r2,3), 'Đánh giá': tag})
                        except Exception as ex:
                            st.caption(f"⚠️ Lỗi tính {col}: {ex}")
                    if compare_rows:
                        st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)
                    else:
                        st.warning("⚠️ Không khớp được ngày.")

                alert_cols = ['storm','heavy_rain','heatwave','lightning','flood_risk']
                if all(c in df_pred.columns for c in alert_cols):
                    alert_days = df_pred[df_pred[alert_cols].any(axis=1)]
                    if len(alert_days) > 0:
                        st.markdown(f'<p class="section-title">⚠️ Ngày có cảnh báo ({len(alert_days)} ngày)</p>',
                                    unsafe_allow_html=True)
                        def _mk_ac(row) -> str:
                            import datetime as _dt
                            dt_raw = str(row.get('datetime', ''))[:10]
                            try:
                                dto    = _dt.date.fromisoformat(dt_raw)
                                wd     = ['Thứ 2','Thứ 3','Thứ 4','Thứ 5','Thứ 6','Thứ 7','CN']
                                dt_lbl = f"{wd[dto.weekday()]} · {dto.strftime('%d/%m/%Y')}"
                            except Exception:
                                dt_lbl = dt_raw
                            temp = float(row.get('temperature', 0) or 0)
                            hum  = float(row.get('relative_humidity', 0) or 0)
                            rain = float(row.get('precipitation', 0) or 0)
                            ws   = float(row.get('wind_speed', 0) or 0)
                            uv   = float(row.get('uv_index', 0) or 0)
                            if   temp >= 35: bg = "linear-gradient(145deg,#b91c1c,#dc2626)"
                            elif temp >= 30: bg = "linear-gradient(145deg,#c2410c,#ea580c)"
                            elif temp >= 24: bg = "linear-gradient(145deg,#1d4ed8,#2563eb)"
                            else:            bg = "linear-gradient(145deg,#15803d,#16a34a)"
                            if   row.get('storm'):      css, icon = "c-storm",    "⛈️"
                            elif row.get('lightning'):  css, icon = "c-lightning","⚡"
                            elif row.get('flood_risk'): css, icon = "c-flood",    "🚨"
                            elif row.get('heavy_rain'): css, icon = "c-rain",     "🌊"
                            elif row.get('heatwave'):   css, icon = "c-heat",     "🔥"
                            else:                       css, icon = "c-mix",      "⚠️"
                            bds = ""
                            if row.get('storm'):      bds += '<span class="ac-b">⛈️ Dông</span>'
                            if row.get('heavy_rain'): bds += '<span class="ac-b">🌊 Mưa lớn</span>'
                            if row.get('heatwave'):   bds += '<span class="ac-b">🔥 Nắng nóng</span>'
                            if row.get('lightning'):  bds += '<span class="ac-b">⚡ Sét</span>'
                            if row.get('flood_risk'): bds += '<span class="ac-b">🚨 Lũ</span>'
                            return f"""
<div class="ac {css}" style="background:{bg}">
  <div class="ac-hd"><div class="ac-date">{dt_lbl}</div><div class="ac-icon">{icon}</div></div>
  <div class="ac-temp">{temp:.1f}°C</div>
  <div class="ac-meta">💧<b>{hum:.0f}%</b> · 🌧️<b>{rain:.1f}mm</b> · 💨<b>{ws:.1f}m/s</b> · ☀️UV<b>{uv:.1f}</b></div>
  <div class="ac-badges">{bds}</div>
</div>"""
                        html = "".join(_mk_ac(r.to_dict()) for _, r in alert_days.iterrows())
                        st.markdown(f'<div class="alert-grid">{html}</div>', unsafe_allow_html=True)

                st.markdown('<p class="section-title">Tổng hợp</p>', unsafe_allow_html=True)
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Nhiệt độ TB", f"{df_pred['temperature'].mean():.1f}°C")
                sc2.metric("Max", f"{df_pred['temperature'].max():.1f}°C")
                sc3.metric("Min", f"{df_pred['temperature'].min():.1f}°C")
                if 'precipitation' in df_pred:
                    sc4.metric("Tổng mưa", f"{df_pred['precipitation'].sum():.1f} mm")

                render_advice_section(df_pred)

                os.makedirs('outputs', exist_ok=True)
                ts  = datetime.now().strftime('%Y%m%d_%H%M%S')
                out = f"outputs/forecast_{ts}.csv"
                df_pred.to_csv(out, index=False, encoding='utf-8-sig')
                st.success(f"✅ Đã lưu: `{out}`")

            except Exception as e:
                st.error(f"❌ Lỗi: {e}")
                with st.expander("🔍 Chi tiết lỗi"):
                    st.code(traceback.format_exc())

    st.markdown("---")
    render_diagnostics_panel()


# ═══════════════════════════════════════════════════════════════
#  DỰ BÁO TƯƠNG LAI — đồng bộ predict_future_today.py mới
# ═══════════════════════════════════════════════════════════════
elif menu == "🔮 Dự báo Tương lai":
    st.title("🔮 Dự báo Tương lai — Live Data")
    today = datetime.now().date()

    st.markdown(f"""
<div class="info-box">
<b>Quy trình (đồng bộ predict_future_today.py):</b><br>
1. Load CSV 2015-2025 + kéo live API đến <b>hôm nay</b> (bù gap bằng Forecast API)<br>
2. Train CNN 1D + LSTM — <b>22 biến input</b> (giống CSV model) → <b>7 biến output</b><br>
3. Dự báo N ngày bắt đầu đúng từ <b>ngày mai ({today + timedelta(days=1)})</b><br>
4. MC Dropout uncertainty (±95% CI)<br>
<i>⚠️ Ground truth chưa tồn tại — không có metric đánh giá</i>
</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        n_days = st.slider("📅 Số ngày dự báo (từ hôm nay):",
                           min_value=1, max_value=90, value=7, step=1, key="live_days")
        days_back = st.slider("Days of historical data to fetch for training (180–730)",
                              min_value=180, max_value=730, value=540, step=10, key="days_back")
    with c2:
        quick        = st.checkbox("⚡ Quick train (5 epochs)", value=False)
        use_existing = st.checkbox("♻️ Dùng model live đã có (không fetch + train)", value=False)
        use_mc       = st.checkbox("🎲 MC Dropout uncertainty (±95% CI)", value=True)

    fc_start = today + timedelta(days=1)
    fc_end   = today + timedelta(days=n_days)
    st.info(f"📅 Sẽ dự báo: **{fc_start}** → **{fc_end}** ({n_days} ngày) | "
            f"Input: **22 biến** | Output: **7 biến**")

    if st.button("🚀 Bắt đầu", type="primary", use_container_width=True):
        try:
            # Import đúng hàm từ predict_future_today.py đã sửa
            from predict_future_today import (
                fetch_and_combine_live_data, train_live_model,
                load_existing_live_model, predict_future
            )

            if use_existing:
                st.info("♻️ Load model live đã có...")
                artifacts = load_existing_live_model()
                seed_path = LIVE_CSV if os.path.exists(LIVE_CSV) else CSV_PATH
                df_live   = pd.read_csv(seed_path, encoding='utf-8-sig')
                df_live['datetime'] = pd.to_datetime(df_live['datetime'])
                for col in artifacts['feat_cols']:
                    if col not in df_live.columns:
                        df_live[col] = 0.0
                artifacts['df'] = df_live
                df_live_display = df_live
                n_feat_live = len(artifacts['feat_cols'])
                st.info(f"Model đã load: {n_feat_live} biến input → {len(artifacts['tgt_cols'])} biến output")
            else:
                prog = st.progress(0, text="📡 Đang lấy dữ liệu API (CSV + live đến hôm nay)...")
                # fetch_and_combine_live_data trả về (df, use_features)
                df_live, use_features = fetch_and_combine_live_data(days_back=days_back)
                n_feat_live = len(use_features)
                prog.progress(40, text=f"✅ Lấy {len(df_live):,} ngày "
                              f"({df_live['datetime'].min().date()} → {df_live['datetime'].max().date()}) "
                              f"| {n_feat_live} biến")

                prog.progress(50, text=f"🏗️ Train CNN-LSTM ({n_feat_live} input → 7 output)...")
                # train_live_model nhận (df, use_features, quick, use_ensemble)
                artifacts = train_live_model(df_live, use_features, quick=quick)
                prog.progress(100, text="✅ Hoàn tất train!")
                df_live_display = df_live
                st.success(f"✅ Dữ liệu live: {df_live['datetime'].min().date()} → "
                           f"{df_live['datetime'].max().date()} ({len(df_live):,} ngày) | "
                           f"{len(artifacts['feat_cols'])} biến input")

            # Forecast — predict_future sẽ tự gán ngày từ TODAY+1
            st.info(f"🔮 Dự báo {n_days} ngày: {fc_start} → {fc_end}...")
            seed_df = artifacts.get('df', df_live_display)
            for col in artifacts['feat_cols']:
                if col not in seed_df.columns:
                    seed_df[col] = 0.0

            # use_mc từ checkbox
            df_pred = predict_future(artifacts, seed_df, n_days, use_mc=use_mc)

            # Kiểm tra ngày dự báo đúng
            pred_start = pd.to_datetime(df_pred['datetime'].iloc[0]).date()
            pred_end   = pd.to_datetime(df_pred['datetime'].iloc[-1]).date()
            if pred_start != fc_start:
                st.warning(f"⚠️ Ngày bắt đầu dự báo: {pred_start} (kỳ vọng {fc_start})")
            else:
                st.success(f"✅ Dự báo: {pred_start} → {pred_end} ({n_days} ngày) | "
                           f"{len(artifacts['feat_cols'])} biến input → {len(artifacts['tgt_cols'])} biến output")

            st.markdown("---")
            st.markdown(f"### Kết quả dự báo — {n_days} ngày từ {fc_start}")

            # Weather cards
            for i in range(0, len(df_pred), 3):
                sl   = df_pred.iloc[i:i+3]
                cols = st.columns(len(sl))
                for cu, (_, row) in zip(cols, sl.iterrows()):
                    with cu:
                        st.markdown(render_weather_card(row.to_dict()), unsafe_allow_html=True)

            # Bảng đầy đủ + uncertainty
            with st.expander("📋 Bảng dữ liệu đầy đủ (7 biến + uncertainty)", expanded=False):
                show_cols = ['datetime'] + [c for c in MODEL_TARGETS if c in df_pred.columns]
                # Đảm bảo precipitation_probability hiển thị
                if 'precipitation_probability' not in show_cols and 'precipitation_probability' in df_pred.columns:
                    prec_idx = show_cols.index('precipitation') + 1 if 'precipitation' in show_cols else len(show_cols)
                    show_cols.insert(prec_idx, 'precipitation_probability')
                # Thêm cột std nếu có
                std_cols  = [f'{c}_std' for c in MODEL_TARGETS if f'{c}_std' in df_pred.columns]
                df_show   = df_pred[show_cols + std_cols].copy()
                df_show['datetime'] = pd.to_datetime(df_show['datetime']).dt.strftime('%Y-%m-%d')
                for c in df_show.select_dtypes(include=[float]).columns:
                    df_show[c] = df_show[c].round(2)
                rename = {'datetime':'Ngày','temperature':'T°C','precipitation':'Mưa(mm)',
                          'precipitation_probability':'XS mưa(%)',
                          'wind_speed':'Gió(m/s)','wind_direction':'Hướng(°)',
                          'wind_gust':'Giật(m/s)','uv_index':'UV',
                          'temperature_std':'T±σ','precipitation_std':'Rain±σ',
                          'precipitation_probability_std':'PP±σ'}
                st.dataframe(df_show.rename(columns=rename), use_container_width=True, hide_index=True)

            # So sánh API nếu khoảng đã qua
            df_actual_live = None
            end_s   = str(df_pred['datetime'].iloc[-1])[:10]
            start_s = str(df_pred['datetime'].iloc[0])[:10]
            arc_lim = (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')
            if end_s <= arc_lim:
                try:
                    df_actual_live = fetch_enriched_daily(LAT, LON, start_s, end_s)
                    df_actual_live['datetime'] = pd.to_datetime(df_actual_live['datetime'])
                    st.info(f"📡 Lấy được {len(df_actual_live)} ngày thực tế để so sánh")
                except Exception:
                    pass

            # Biểu đồ tổng quan
            st.markdown('<p class="section-title">Biểu đồ dự báo</p>', unsafe_allow_html=True)
            st.plotly_chart(
                plot_overview_5panel(df_pred, df_actual_live, " | Dự báo tương lai"),
                use_container_width=True)

            with st.expander("📊 Biểu đồ chi tiết từng biến", expanded=False):
                st.plotly_chart(
                    plot_forecast_comparison(df_pred, df_actual_live,
                        f"Dự báo tương lai — {start_s} → {end_s}"),
                    use_container_width=True)

            # Uncertainty summary
            if use_mc and 'temperature_std' in df_pred.columns:
                st.markdown('<p class="section-title">📊 Uncertainty (95% CI)</p>', unsafe_allow_html=True)
                uc1, uc2, uc3 = st.columns(3)
                uc1.metric("Temp σ trung bình", f"±{df_pred['temperature_std'].mean():.2f}°C")
                if 'precipitation_std' in df_pred.columns:
                    uc2.metric("Rain σ trung bình", f"±{df_pred['precipitation_std'].mean():.2f}mm")
                if 'wind_speed_std' in df_pred.columns:
                    uc3.metric("Wind σ trung bình", f"±{df_pred['wind_speed_std'].mean():.2f}m/s")

            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Nhiệt độ TB", f"{df_pred['temperature'].mean():.1f}°C")
            t2.metric("Max",         f"{df_pred['temperature'].max():.1f}°C")
            t3.metric("Min",         f"{df_pred['temperature'].min():.1f}°C")
            if 'precipitation' in df_pred:
                t4.metric("Tổng mưa", f"{df_pred['precipitation'].sum():.1f} mm")

            render_advice_section(df_pred)

            os.makedirs('outputs', exist_ok=True)
            ts  = datetime.now().strftime('%Y%m%d_%H%M%S')
            out = f"outputs/future_forecast_{ts}.csv"
            df_pred.to_csv(out, index=False, encoding='utf-8-sig')
            st.success(f"✅ Đã lưu: `{out}`")

        except Exception as e:
            st.error(f"❌ Lỗi: {e}")
            with st.expander("🔍 Chi tiết lỗi"):
                st.code(traceback.format_exc())

    st.markdown("---")
    render_diagnostics_panel()


# ═══════════════════════════════════════════════════════════════
#  METRICS & ĐÁNH GIÁ — thêm Bias, Classification, đọc eval report
# ═══════════════════════════════════════════════════════════════
elif menu == "📈 Metrics & Đánh giá":
    st.title("📈 Metrics & Đánh giá Model")

    mr_path = os.path.join(MODEL_DIR, 'multi_results.json')
    if not os.path.exists(mr_path):
        st.warning("⚠️ Chưa có kết quả training.")
        st.info("Chạy: `python train_monthly.py`")
        st.stop()

    with open(mr_path, 'r', encoding='utf-8') as f:
        mr = json.load(f)

    st.markdown('<p class="section-title">Thông tin Training</p>', unsafe_allow_html=True)
    g1, g2, g3, g4, g5, g6 = st.columns(6)
    g1.metric("Model",      mr.get('model_type', 'N/A'))
    g2.metric("Epochs",     mr.get('epochs_trained', 'N/A'))
    g3.metric("Seq len",    mr.get('seq_len', SEQ_LEN))
    g4.metric("n_features", mr.get('n_features', 'N/A'))
    g5.metric("n_targets",  mr.get('n_targets', 'N/A'))
    g6.metric("Split",      f"70/15/{int(mr.get('test_ratio',0.15)*100)}%")

    st.markdown(f"""
<div class="info-box">
<b>Data range:</b> <code>{mr.get('data_range','')}</code> &nbsp;|&nbsp;
<b>Trained:</b> <code>{str(mr.get('training_date',''))[:19]}</code><br>
<b>Best val loss:</b> <code>{mr.get('best_val_loss',0):.5f}</code> &nbsp;|&nbsp;
<b>Final train loss:</b> <code>{mr.get('final_train_loss',0):.5f}</code>
</div>""", unsafe_allow_html=True)

    mpt = mr.get('metrics_per_target', {})
    if not mpt:
        st.info("Chưa có metrics per target."); st.stop()

    # Bảng metrics regression
    st.markdown('<p class="section-title">Regression Metrics — Test Set (7 biến output)</p>',
                unsafe_allow_html=True)
    rows = []
    for col, m in mpt.items():
        r2 = m.get('r2', 0)
        rows.append({'Biến': col, 'Unit': UNIT_MAP.get(col,''),
                     'RMSE': round(m.get('rmse',0),3), 'MAE': round(m.get('mae',0),3),
                     'R²': round(r2,3), 'OK?': '✅ Tốt' if r2 > 0 else '⚠️ Check'})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Charts
    st.markdown('<p class="section-title">Biểu đồ RMSE & MAE</p>', unsafe_allow_html=True)
    st.plotly_chart(plot_metrics_bar(mpt), use_container_width=True)

    st.markdown('<p class="section-title">Biểu đồ R² Score</p>', unsafe_allow_html=True)
    st.plotly_chart(plot_r2_bar(mpt), use_container_width=True)

    # Radar
    st.markdown('<p class="section-title">Biểu đồ Radar — Tổng hợp chất lượng</p>',
                unsafe_allow_html=True)
    cols_radar = list(mpt.keys())
    rmse_vals  = [mpt[c].get('rmse',0) for c in cols_radar]
    mae_vals   = [mpt[c].get('mae', 0) for c in cols_radar]
    r2_vals    = [mpt[c].get('r2',  0) for c in cols_radar]
    max_rmse   = max(rmse_vals) or 1; max_mae = max(mae_vals) or 1
    rmse_norm  = [v/max_rmse for v in rmse_vals]
    mae_norm   = [v/max_mae  for v in mae_vals]
    r2_norm    = [max(0.0, min(1.0, (1-r)/2)) for r in r2_vals]

    fig_radar = go.Figure()
    for vals, name, color in [
        (rmse_norm, 'RMSE (chuẩn hoá)', '#e74c3c'),
        (mae_norm,  'MAE (chuẩn hoá)',  '#3498db'),
        (r2_norm,   '1−R² (nhỏ=tốt)',   '#27ae60'),
    ]:
        fig_radar.add_trace(go.Scatterpolar(
            r=vals+[vals[0]], theta=cols_radar+[cols_radar[0]],
            fill='toself', fillcolor=f'rgba({",".join(str(int(c,16)) for c in [color[1:3],color[3:5],color[5:7]])},0.15)',
            line=dict(color=color, width=2), name=name))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,1],
                   tickvals=[0,0.25,0.5,0.75,1], ticktext=['Tốt','0.25','0.5','0.75','Kém'])),
        height=480, legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center'),
        template='plotly_white',
        title=dict(text='Radar — Chất lượng dự báo (nhỏ = tốt)', font=dict(size=13,color='#1565c0')))
    st.plotly_chart(fig_radar, use_container_width=True)

    # Detail subplot
    st.markdown('<p class="section-title">Chi tiết RMSE / MAE / R² từng biến</p>', unsafe_allow_html=True)
    n_vars  = len(mpt); n_cols2 = 2; n_rows2 = (n_vars+1)//n_cols2
    fig_det = make_subplots(rows=n_rows2, cols=n_cols2,
        subplot_titles=[f"{c} [{UNIT_MAP.get(c,'')}]" for c in mpt.keys()],
        vertical_spacing=0.12, horizontal_spacing=0.10)
    for idx, (col, m) in enumerate(mpt.items()):
        ri = idx//n_cols2+1; ci = idx%n_cols2+1
        r2 = m.get('r2',0); rmse = m.get('rmse',0); mae = m.get('mae',0)
        c_rmse = '#27ae60' if rmse<2 else ('#f39c12' if rmse<5 else '#e74c3c')
        c_mae  = '#27ae60' if mae<1.5 else ('#f39c12' if mae<4 else '#e74c3c')
        c_r2   = '#27ae60' if r2>0.5 else ('#f39c12' if r2>0 else '#e74c3c')
        fig_det.add_trace(go.Bar(x=['RMSE','MAE'], y=[rmse,mae],
            marker_color=[c_rmse,c_mae], text=[f'{rmse:.3f}',f'{mae:.3f}'],
            textposition='outside', name=col, showlegend=False, width=0.4), row=ri, col=ci)
        fig_det.add_annotation(xref='x domain', yref='y domain', x=0.98, y=0.95,
            text=f"R²={r2:.3f}", showarrow=False, font=dict(size=11,color=c_r2),
            bgcolor='rgba(255,255,255,0.8)', bordercolor=c_r2, borderwidth=1, row=ri, col=ci)
    fig_det.update_layout(height=max(350,n_rows2*220), template='plotly_white',
        title=dict(text='RMSE/MAE/R² từng biến', font=dict(size=13,color='#1565c0')),
        margin=dict(t=60))
    st.plotly_chart(fig_det, use_container_width=True)
    st.caption("🟢 Xanh: tốt | 🟡 Cam: chấp nhận | 🔴 Đỏ: cần cải thiện")

    # Config model
    st.markdown('<p class="section-title">Cấu hình Model</p>', unsafe_allow_html=True)
    feat = mr.get('feature_cols', MODEL_FEATURES)
    tgt  = mr.get('target_cols',  MODEL_TARGETS)
    feat_tags = "".join(f'<span class="cfg-tag">{c}</span>' for c in feat)
    tgt_tags  = "".join(f'<span class="cfg-tag">{c}{" ["+UNIT_MAP.get(c,"")+"]" if UNIT_MAP.get(c,"") else ""}</span>' for c in tgt)
    st.markdown(f"""
<div class="cfg-wrap">
  <div class="cfg-box">
    <h4>⚙️ Tham số</h4>
    <div class="cfg-row">Architecture <span>CNN 1D + LSTM</span></div>
    <div class="cfg-row">Optimizer <span>Adam · lr={mr.get('learning_rate','3e-4')}</span></div>
    <div class="cfg-row">Seq Length <span>{mr.get('seq_len',SEQ_LEN)} ngày</span></div>
    <div class="cfg-row">Epochs <span>{mr.get('epochs_trained','N/A')}</span></div>
    <div class="cfg-row">Train/Val/Test <span>{mr.get('n_train_samples',0):,}/{mr.get('n_val_samples',0):,}/{mr.get('n_test_samples',0):,}</span></div>
    <div class="cfg-row">Data range <span>{mr.get('data_range','')}</span></div>
  </div>
  <div class="cfg-box">
    <h4>📥 Input ({len(feat)} biến)</h4>
    <div style="margin-bottom:10px;line-height:1.8">{feat_tags}</div>
    <h4>📤 Output ({len(tgt)} biến)</h4>
    <div style="line-height:1.8">{tgt_tags}</div>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    render_diagnostics_panel()


# ═══════════════════════════════════════════════════════════════
#  HƯỚNG DẪN
# ═══════════════════════════════════════════════════════════════
else:
    st.title("ℹ️ Hướng dẫn Sử dụng")
    tab1, tab2, tab3, tab4 = st.tabs(["🔧 Cài đặt", "📊 Dự báo CSV", "🔮 Tương lai", "📈 Metrics"])

    with tab1:
        st.markdown(f"""
### Thứ tự chạy lần đầu
```bash
pip install -r requirements.txt
python data_merge_api.py        # Tạo CSV 22 biến (~20 phút)
python train_monthly.py         # Train CNN+LSTM (~30-60 phút)
python evaluate_with_baselines.py --all-targets  # Evaluation đầy đủ
streamlit run app.py
```

### Logic dữ liệu
| File | Nội dung |
|------|---------|
| `{HOURLY_CSV}` | CSV gốc hourly, 5 biến |
| `{CSV_PATH}` | CSV daily, **22 biến input** |
| `{LIVE_CSV}` | Dữ liệu live (dự báo tương lai) |
""")

    with tab2:
        st.markdown(f"""
### 📊 Dự báo CSV
- **Input**: `{CSV_PATH}` — 2015-01-01 → 2025-01-01
- **Model**: CNN 1D + LSTM | **22 biến input → 7 biến output**
- **Split**: 70% / 15% / 15% chronological (NO random split)
- **Dự báo**: tối đa 90 ngày sau 2025-01-01 (kéo slider)
- **So sánh**: AI vs Open-Meteo Archive API + RMSE/MAE/Bias

**22 biến INPUT** (10 gốc + 11 mới + 1 fallback):  
`temperature`, `dewpoint_temperature`, `relative_humidity`, `wind_speed`,  
`wind_direction`, `precipitation`, `cloud_cover`, `pressure`, `wind_gust`, `uv_index`,  
`shortwave_radiation`, `direct_radiation`, `diffuse_radiation`,  
`cloudcover_low/mid/high`, `visibility`, `soil_temperature_0cm`,  
`soil_moisture_0_1cm`, `wind_u_component_10m`, `wind_v_component_10m`
""")

    with tab3:
        st.markdown(f"""
### 🔮 Dự báo Tương lai

1. **Fetch data**: CSV 2015-2025 + live API đến **hôm nay** (tự bù gap 5 ngày)
2. **Train**: CNN-LSTM với **22 biến input** (giống CSV model)
3. **Dự báo**: bắt đầu đúng từ **TODAY+1** (ngày bấm nút)
4. **Uncertainty**: MC Dropout 20 samples → ±95% CI

```bash
python predict_future_today.py --days 30      # dự báo 30 ngày
python predict_future_today.py --quick        # train nhanh 5 epochs
python predict_future_today.py --no-retrain   # dùng model cũ
python predict_future_today.py --no-mc        # không có uncertainty
```
""")

    with tab4:
        st.markdown("""
### 📈 Full Evaluation Suite

```bash
# Đánh giá tất cả 7 biến
python evaluate_with_baselines.py --all-targets

# Chỉ đánh giá temperature
python evaluate_with_baselines.py --target temperature

# Tùy chỉnh CV
python evaluate_with_baselines.py --n-splits 5 --test-size 60
```

| Metric | Mô tả | Ngưỡng tốt |
|--------|-------|-----------|
| RMSE   | Root Mean Squared Error | Nhỏ |
| MAE    | Mean Absolute Error | Nhỏ |
| **Bias (ME)** | **Mean Error (có dấu)** | **≈ 0** |
| R²     | Coefficient of Determination | **> 0** |
| **Accuracy** | **% dự báo đúng rain/no-rain** | **Cao** |
| **F1**  | **Harmonic mean Precision+Recall** | **Cao** |
| **AUC** | **Area Under ROC Curve** | **> 0.5** |
""")

    st.markdown("---")
    st.markdown("""
**Trường**: HUTECH — Viện Kỹ Thuật (Robot và Trí Tuệ Nhân Tạo)  
**Lớp**: 23DRTA1  
**Thành viên**: Lại Đỗ Minh Quân · Hồ Ấn Triệu · Nguyễn Vũ Thanh · Lê Bá Hoàng · Nguyễn Thị Thủy Tiên
""")


# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#aaa;padding:12px;font-size:.85rem'>"
    "© 2026 HUTECH · Robot và Trí Tuệ Nhân Tạo · Dự báo Thời tiết Huế"
    "</div>",
    unsafe_allow_html=True
)