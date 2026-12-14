"""
weather_api.py — Open-Meteo integration (v4 - Extended)

Biến gốc (11 biến model input):
  temperature, dewpoint_temperature, relative_humidity,
  wind_speed, wind_direction, precipitation, precipitation_probability,
  cloud_cover, pressure, wind_gust, uv_index

Biến MỚI thêm vào (11 biến):
  shortwave_radiation, direct_radiation, diffuse_radiation,
  cloudcover_low, cloudcover_mid, cloudcover_high,
  visibility, soil_temperature_0cm, soil_moisture_0_1cm,
  wind_u_component_10m, wind_v_component_10m
"""

import requests
import pandas as pd
import numpy as np
import math
import time
from datetime import datetime, timedelta


class OpenMeteoError(Exception):
    pass


WEATHER_CODE_MAP = {
    0:  ("Troi quang",         "☀️"),  1:  ("It may",              "🌤️"),
    2:  ("Nhieu may",          "⛅"),   3:  ("May che phu",         "☁️"),
    45: ("Suong mu",           "🌫️"),  48: ("Suong mu dong bang",  "🌫️"),
    51: ("Mua phun nhe",       "🌦️"),  53: ("Mua phun vua",        "🌦️"),
    55: ("Mua phun nang",      "🌧️"),  61: ("Mua nhe",             "🌧️"),
    63: ("Mua vua",            "🌧️"),  65: ("Mua to",              "🌧️"),
    80: ("Mua rao nhe",        "🌦️"),  81: ("Mua rao vua",         "🌧️"),
    82: ("Mua rao nang",       "⛈️"),  95: ("Dong",                "⛈️"),
    96: ("Dong + mua da",      "⛈️"),  99: ("Dong + mua da lon",   "⛈️"),
}


def map_weather_code(code) -> tuple:
    if pd.isna(code):
        return ("Khong ro", "❓")
    return WEATHER_CODE_MAP.get(int(code), ("Khong ro", "❓"))


def get_weather_alerts(row: dict) -> dict:
    precip    = row.get('precipitation', 0) or 0
    wind_gust = row.get('wind_gust', 0) or 0
    temp      = row.get('temperature', 0) or 0
    wcode     = int(row.get('weather_code', 0) or 0)
    return {
        'storm'      : wcode in (95, 96, 99) or wind_gust > 17,
        'heavy_rain' : precip > 50,
        'heatwave'   : temp > 38,
        'lightning'  : wcode in (95, 96, 99),
        'flood_risk' : precip > 100,
    }


# ─── ARCHIVE API VARIABLES ────────────────────────────────────────────────────
#
# Chiến lược lấy dữ liệu:
#
# A) fetch_enriched_daily (dùng cho data_merge_api + forecast_next_month):
#    Bước 1: Daily API → 14 biến daily mean/sum
#    Bước 2: Hourly API → 8 biến chỉ có dạng hourly → aggregate daily
#
# B) fetch_hourly_full (MỚI — dùng cho predict_future_today live pipeline):
#    Kéo 20 biến HOURLY đầy đủ → resample về daily mean
#    Giống hệt cách CSV gốc (oiko_hue_2015_to_2025.csv):
#      CSV gốc: 24 hàng/ngày (hourly) → resample D mean → 1 hàng/ngày
#      Live API: 24 giá trị/ngày (hourly) → resample D mean → 1 hàng/ngày
#    => Đảm bảo nhất quán với training data

# ── DAILY vars (có sẵn trong Archive daily API) ──────────────────────────────
ARCHIVE_DAILY_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_direction_10m_dominant",
    "precipitation_sum",
    "precipitation_hours",
    "cloud_cover_mean",
    "pressure_msl_mean",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "direct_radiation_sum",
    "diffuse_radiation_sum",
    "uv_index_max",
    "weather_code",
]

# ── HOURLY vars (8 biến chỉ có dạng hourly — dùng trong fetch_enriched_daily) ─
ARCHIVE_HOURLY_VARS = [
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "soil_temperature_0cm",
    "soil_moisture_0_to_1cm",
    "wind_u_component_10m",
    "wind_v_component_10m",
]

# ── HOURLY FULL (20 biến — dùng trong fetch_hourly_full cho live pipeline) ────
# Kéo hourly → resample daily mean, GIỐNG CSV gốc oiko_hue_2015_to_2025.csv
# (CSV gốc: 24h/ngày → mean → 1 hàng/ngày)
ARCHIVE_HOURLY_FULL_VARS = [
    # Nhóm 1: 5 biến giống CSV gốc
    "temperature_2m",            # → temperature (°C)
    "dewpoint_2m",               # → dewpoint_temperature (°C)
    "relative_humidity_2m",      # → relative_humidity (%)
    "wind_speed_10m",            # → wind_speed (m/s)
    "wind_direction_10m",        # → wind_direction (°)
    # Nhóm 2: biến bổ sung
    "precipitation",             # → precipitation (mm) — dùng sum
    "surface_pressure",          # → pressure (hPa)
    "cloud_cover",               # → cloud_cover (%)
    "wind_gusts_10m",            # → wind_gust (m/s) — dùng max
    "shortwave_radiation",       # → shortwave_radiation (W/m²)
    "direct_radiation",          # → direct_radiation (W/m²)
    "diffuse_radiation",         # → diffuse_radiation (W/m²)
    # Nhóm 3: biến chỉ có hourly
    "cloud_cover_low",           # → cloudcover_low (%)
    "cloud_cover_mid",           # → cloudcover_mid (%)
    "cloud_cover_high",          # → cloudcover_high (%)
    "visibility",                # → visibility (m)
    "soil_temperature_0cm",      # → soil_temperature_0cm (°C)
    "soil_moisture_0_to_1cm",    # → soil_moisture_0_1cm (m³/m³)
    "wind_u_component_10m",      # → wind_u_component_10m (m/s)
    "wind_v_component_10m",      # → wind_v_component_10m (m/s)
]

# Map tên API hourly → tên chuẩn model
HOURLY_FULL_COL_MAP = {
    "temperature_2m"          : "temperature",
    "dewpoint_2m"             : "dewpoint_temperature",
    "relative_humidity_2m"    : "relative_humidity",
    "wind_speed_10m"          : "wind_speed",
    "wind_direction_10m"      : "wind_direction",
    "precipitation"           : "precipitation",
    "surface_pressure"        : "pressure",
    "cloud_cover"             : "cloud_cover",
    "wind_gusts_10m"          : "wind_gust",
    "shortwave_radiation"     : "shortwave_radiation",
    "direct_radiation"        : "direct_radiation",
    "diffuse_radiation"       : "diffuse_radiation",
    "cloud_cover_low"         : "cloudcover_low",
    "cloud_cover_mid"         : "cloudcover_mid",
    "cloud_cover_high"        : "cloudcover_high",
    "visibility"              : "visibility",
    "soil_temperature_0cm"    : "soil_temperature_0cm",
    "soil_moisture_0_to_1cm"  : "soil_moisture_0_1cm",
    "wind_u_component_10m"    : "wind_u_component_10m",
    "wind_v_component_10m"    : "wind_v_component_10m",
}

# Biến dùng sum thay vì mean khi aggregate hourly → daily
HOURLY_SUM_VARS   = {"precipitation"}
# Biến dùng max thay vì mean
HOURLY_MAX_VARS   = {"wind_gusts_10m"}

ARCHIVE_COL_MAP = {
    "temperature_2m_mean"          : "temperature",
    "relative_humidity_2m_mean"    : "relative_humidity",
    "wind_speed_10m_mean"          : "wind_speed",
    "wind_direction_10m_dominant"  : "wind_direction",
    "precipitation_sum"            : "precipitation",
    "cloud_cover_mean"             : "cloud_cover",
    "pressure_msl_mean"            : "pressure",
    "wind_gusts_10m_max"           : "wind_gust",
    "uv_index_max"                 : "uv_index",
    "weather_code"                 : "weather_code",
}

# Biến mới cần tính riêng từ daily sums → W/m²
ARCHIVE_NEW_EXTRA = {
    "shortwave_radiation_sum" : "shortwave_radiation",
    "direct_radiation_sum"    : "direct_radiation",
    "diffuse_radiation_sum"   : "diffuse_radiation",
}


def _calc_precip_prob(prec: pd.Series, hours: pd.Series, rh: pd.Series) -> pd.Series:
    """Ước tính xác suất mưa từ precipitation_sum + hours + relative_humidity."""
    prec  = pd.to_numeric(prec,  errors='coerce').fillna(0)
    hours = pd.to_numeric(hours, errors='coerce').fillna(0)
    rh    = pd.to_numeric(rh,    errors='coerce').fillna(70)
    prob  = pd.Series(0.0, index=prec.index)
    mask  = prec > 0
    ph    = (hours / 24.0 * 100).clip(0, 100)
    pp    = (prec  / 10.0 * 40 + 50).clip(50, 95)
    prob[mask] = (ph[mask] * 0.5 + pp[mask] * 0.5)
    base  = (rh / 100.0 * 20).clip(5, 20)
    prob[~mask] = base[~mask]
    return prob.round(1)


def _calc_uv(uv: pd.Series, radiation: pd.Series) -> pd.Series:
    """Dùng uv_index_max nếu có, ước tính từ shortwave cho năm cũ."""
    uv  = pd.to_numeric(uv,        errors='coerce')
    rad = pd.to_numeric(radiation, errors='coerce')
    est = (rad * 0.25).clip(0, 15)
    return uv.fillna(est).fillna(0)


def _cloud_from_wcode(wcode_series: pd.Series) -> pd.Series:
    """Ước tính cloud_cover (%) từ weather_code khi API trả về null."""
    mapping = {
        0: 5, 1: 15, 2: 50, 3: 85,
        45: 90, 48: 90,
        51: 70, 53: 75, 55: 80,
        61: 80, 63: 85, 65: 90,
        80: 75, 81: 85, 82: 90,
        95: 95, 96: 95, 99: 95,
    }
    wc = pd.to_numeric(wcode_series, errors='coerce').fillna(0).astype(int)
    return wc.map(mapping).fillna(60).astype(float)


def _radiation_sum_to_daily_mean(rad_sum: pd.Series) -> pd.Series:
    """Chuyển radiation_sum (MJ/m²/day) → W/m² trung bình ngày (chia 3600*24/1e6 * 1e6/3600/24)."""
    rad = pd.to_numeric(rad_sum, errors='coerce')
    # 1 MJ/m2/day = 1e6 J / (24*3600 s) = 11.574 W/m2
    return (rad * 1e6 / 86400.0).fillna(0).clip(lower=0)


def _add_derived_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính các giá trị phụ suy ra từ dữ liệu API:
    - dewpoint_temperature : Magnus formula
    - precipitation_probability : ước tính
    - uv_index  : ước tính từ shortwave radiation
    - cloud_cover: ước tính từ weather_code khi null
    - pressure  : fallback 1010 hPa
    - shortwave_radiation / direct_radiation / diffuse_radiation: từ sum → W/m²
    - visibility: fallback 10000m
    - soil_temperature_0cm / soil_moisture_0_1cm: fallback hợp lý
    - wind_u_component / wind_v_component: tính từ speed+direction nếu null
    - cloudcover_low/mid/high: fallback từ cloud_cover tổng
    """
    # ── dewpoint_temperature ──────────────────────────────────────────────────
    t  = pd.to_numeric(df.get('temperature',       pd.Series(25, index=df.index)), errors='coerce')
    rh = pd.to_numeric(df.get('relative_humidity', pd.Series(70, index=df.index)), errors='coerce')
    td_calc = t - ((100.0 - rh.clip(1, 100)) / 5.0)
    if 'dewpoint_temperature' not in df.columns:
        df['dewpoint_temperature'] = td_calc
    else:
        df['dewpoint_temperature'] = pd.to_numeric(
            df['dewpoint_temperature'], errors='coerce').fillna(td_calc)

    # ── precipitation_probability ─────────────────────────────────────────────
    if 'precipitation_probability' not in df.columns or \
       df['precipitation_probability'].isna().any():
        hours = df.get('_precip_hours', pd.Series(0, index=df.index))
        pp    = _calc_precip_prob(df['precipitation'], hours, rh)
        if 'precipitation_probability' not in df.columns:
            df['precipitation_probability'] = pp
        else:
            df['precipitation_probability'] = df['precipitation_probability'].fillna(pp)

    # ── uv_index ──────────────────────────────────────────────────────────────
    if 'uv_index' not in df.columns or df['uv_index'].isna().any():
        rad = df.get('_shortwave', pd.Series(np.nan, index=df.index))
        uv  = _calc_uv(df.get('uv_index', pd.Series(np.nan, index=df.index)), rad)
        df['uv_index'] = uv

    # ── cloud_cover ───────────────────────────────────────────────────────────
    if 'cloud_cover' not in df.columns or df['cloud_cover'].isna().all():
        df['cloud_cover'] = _cloud_from_wcode(
            df.get('weather_code', pd.Series(0, index=df.index)))
    else:
        cc_est = _cloud_from_wcode(
            df.get('weather_code', pd.Series(0, index=df.index)))
        df['cloud_cover'] = pd.to_numeric(
            df['cloud_cover'], errors='coerce').fillna(cc_est)

    # ── pressure ──────────────────────────────────────────────────────────────
    if 'pressure' not in df.columns or df['pressure'].isna().all():
        df['pressure'] = 1010.0
    else:
        df['pressure'] = pd.to_numeric(
            df['pressure'], errors='coerce').fillna(1010.0)

    # ── shortwave_radiation (W/m² mean) ──────────────────────────────────────
    if '_shortwave' in df.columns:
        sw_wm2 = _radiation_sum_to_daily_mean(df['_shortwave'])
        if 'shortwave_radiation' not in df.columns or df['shortwave_radiation'].isna().all():
            df['shortwave_radiation'] = sw_wm2
        else:
            df['shortwave_radiation'] = pd.to_numeric(
                df['shortwave_radiation'], errors='coerce').fillna(sw_wm2)
    elif 'shortwave_radiation' not in df.columns:
        df['shortwave_radiation'] = 0.0

    # ── direct_radiation ─────────────────────────────────────────────────────
    if '_direct_rad' in df.columns:
        dr_wm2 = _radiation_sum_to_daily_mean(df['_direct_rad'])
        if 'direct_radiation' not in df.columns or df['direct_radiation'].isna().all():
            df['direct_radiation'] = dr_wm2
        else:
            df['direct_radiation'] = pd.to_numeric(
                df['direct_radiation'], errors='coerce').fillna(dr_wm2)
    elif 'direct_radiation' not in df.columns:
        # Ước tính từ shortwave và cloud_cover
        cc = pd.to_numeric(df.get('cloud_cover', 60), errors='coerce').fillna(60)
        df['direct_radiation'] = df['shortwave_radiation'] * (1 - cc / 100.0 * 0.7)

    # ── diffuse_radiation ─────────────────────────────────────────────────────
    if '_diffuse_rad' in df.columns:
        dif_wm2 = _radiation_sum_to_daily_mean(df['_diffuse_rad'])
        if 'diffuse_radiation' not in df.columns or df['diffuse_radiation'].isna().all():
            df['diffuse_radiation'] = dif_wm2
        else:
            df['diffuse_radiation'] = pd.to_numeric(
                df['diffuse_radiation'], errors='coerce').fillna(dif_wm2)
    elif 'diffuse_radiation' not in df.columns:
        df['diffuse_radiation'] = df['shortwave_radiation'] - df['direct_radiation']
        df['diffuse_radiation'] = df['diffuse_radiation'].clip(lower=0)

    # ── cloudcover_low / mid / high ───────────────────────────────────────────
    total_cc = pd.to_numeric(df.get('cloud_cover', 60), errors='coerce').fillna(60)
    for cc_col, frac_lo, frac_hi in [
        ('cloudcover_low',  0.40, 0.55),
        ('cloudcover_mid',  0.25, 0.35),
        ('cloudcover_high', 0.15, 0.25),
    ]:
        if cc_col not in df.columns or df[cc_col].isna().all():
            frac = (frac_lo + frac_hi) / 2
            df[cc_col] = (total_cc * frac).clip(0, 100).round(1)
        else:
            df[cc_col] = pd.to_numeric(df[cc_col], errors='coerce').fillna(
                total_cc * (frac_lo + frac_hi) / 2)

    # ── visibility ────────────────────────────────────────────────────────────
    # Đơn vị: mét. Mặc định 10km (ít mây/mưa), giảm khi mưa nhiều
    if 'visibility' not in df.columns or df['visibility'].isna().all():
        precip = pd.to_numeric(df.get('precipitation', 0), errors='coerce').fillna(0)
        vis_est = (10000 - precip * 50).clip(1000, 10000)
        df['visibility'] = vis_est
    else:
        df['visibility'] = pd.to_numeric(df['visibility'], errors='coerce')
        precip = pd.to_numeric(df.get('precipitation', 0), errors='coerce').fillna(0)
        vis_est = (10000 - precip * 50).clip(1000, 10000)
        df['visibility'] = df['visibility'].fillna(vis_est)

    # ── soil_temperature_0cm ──────────────────────────────────────────────────
    if 'soil_temperature_0cm' not in df.columns or df['soil_temperature_0cm'].isna().all():
        # Đất mặt xấp xỉ nhiệt độ không khí + offset nhỏ
        df['soil_temperature_0cm'] = t + 1.5
    else:
        df['soil_temperature_0cm'] = pd.to_numeric(
            df['soil_temperature_0cm'], errors='coerce').fillna(t + 1.5)

    # ── soil_moisture_0_1cm ───────────────────────────────────────────────────
    # m³/m³, điển hình 0.1-0.4. Tương quan với mưa và độ ẩm
    if 'soil_moisture_0_1cm' not in df.columns or df['soil_moisture_0_1cm'].isna().all():
        precip = pd.to_numeric(df.get('precipitation', 0), errors='coerce').fillna(0)
        sm_est = (0.15 + precip / 100.0 * 0.25 + rh / 100.0 * 0.05).clip(0.05, 0.50)
        df['soil_moisture_0_1cm'] = sm_est.round(4)
    else:
        df['soil_moisture_0_1cm'] = pd.to_numeric(
            df['soil_moisture_0_1cm'], errors='coerce')
        precip = pd.to_numeric(df.get('precipitation', 0), errors='coerce').fillna(0)
        sm_est = (0.15 + precip / 100.0 * 0.25 + rh / 100.0 * 0.05).clip(0.05, 0.50)
        df['soil_moisture_0_1cm'] = df['soil_moisture_0_1cm'].fillna(sm_est)

    # ── wind_u_component_10m / wind_v_component_10m ───────────────────────────
    # U = -speed * sin(dir_rad),  V = -speed * cos(dir_rad)
    ws  = pd.to_numeric(df.get('wind_speed',     0), errors='coerce').fillna(0)
    wd  = pd.to_numeric(df.get('wind_direction', 0), errors='coerce').fillna(0)
    wd_rad = wd * math.pi / 180.0
    u_calc = (-ws * np.sin(wd_rad)).round(4)
    v_calc = (-ws * np.cos(wd_rad)).round(4)

    if 'wind_u_component_10m' not in df.columns or df['wind_u_component_10m'].isna().all():
        df['wind_u_component_10m'] = u_calc
    else:
        df['wind_u_component_10m'] = pd.to_numeric(
            df['wind_u_component_10m'], errors='coerce').fillna(u_calc)

    if 'wind_v_component_10m' not in df.columns or df['wind_v_component_10m'].isna().all():
        df['wind_v_component_10m'] = v_calc
    else:
        df['wind_v_component_10m'] = pd.to_numeric(
            df['wind_v_component_10m'], errors='coerce').fillna(v_calc)

    return df


def _try_fetch_url(url: str, timeout: int = 90, max_retries: int = 3) -> dict:
    """
    Gọi API và trả về json.
    - Timeout 90s
    - Tự động retry 3 lần khi timeout hoặc connection error
    - Khi 400: in lý do thật sự từ response body
    """
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, timeout=timeout)
        except requests.exceptions.Timeout:
            last_exc = OpenMeteoError(
                f"Timeout (>{timeout}s) lan {attempt}/{max_retries}")
            if attempt < max_retries:
                wait = attempt * 5
                print(f"     Timeout, cho {wait}s roi thu lai ({attempt}/{max_retries})...")
                time.sleep(wait)
                continue
            raise last_exc
        except requests.exceptions.ConnectionError as e:
            last_exc = OpenMeteoError(f"Khong ket noi duoc: {e}")
            if attempt < max_retries:
                wait = attempt * 3
                print(f"     Connection error, cho {wait}s roi thu lai ({attempt}/{max_retries})...")
                time.sleep(wait)
                continue
            raise last_exc
        except Exception as e:
            raise OpenMeteoError(f"Request that bai: {e}")

        if resp.status_code == 400:
            try:
                body = resp.json()
                reason = body.get('reason', body.get('error', str(body)))
            except Exception:
                reason = resp.text[:300]
            raise OpenMeteoError(f"400 Bad Request — ly do: {reason}")

        if resp.status_code == 429:
            wait = 30
            print(f"     Rate limit (429), cho {wait}s...")
            time.sleep(wait)
            continue

        if resp.status_code != 200:
            raise OpenMeteoError(f"API tra ve {resp.status_code}: {resp.text[:200]}")

        try:
            return resp.json()
        except Exception as e:
            raise OpenMeteoError(f"Khong parse duoc JSON: {e}")

    raise last_exc or OpenMeteoError("Khong goi duoc API sau nhieu lan thu")


def _build_archive_url(lat, lon, start_date, end_date, vars_list, timezone):
    return (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily={','.join(vars_list)}"
        f"&timezone={timezone}"
    )


def _build_hourly_url(lat, lon, start_date, end_date, vars_list, timezone):
    return (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly={','.join(vars_list)}"
        f"&timezone={timezone}"
    )


def _fetch_hourly_aggregate(lat: float, lon: float,
                             start_date: str, end_date: str,
                             timezone: str = 'Asia/Bangkok') -> pd.DataFrame:
    """
    Kéo hourly data cho các biến KHÔNG có trong Archive daily API,
    rồi aggregate thành daily mean/sum.
    Trả về DataFrame với index là ngày (date).
    Nếu lỗi → trả về DataFrame rỗng (fallback về _add_derived_cols).
    """
    active = list(ARCHIVE_HOURLY_VARS)
    data = None

    for _ in range(len(ARCHIVE_HOURLY_VARS) + 1):
        if not active:
            break
        url = _build_hourly_url(lat, lon, start_date, end_date, active, timezone)
        try:
            data = _try_fetch_url(url)
            break
        except OpenMeteoError as e:
            err = str(e).lower()
            if "400" in err or "bad request" in err:
                # Bỏ biến lỗi, thử lại
                removed = False
                for v in list(active):
                    if v.lower() in err:
                        active.remove(v)
                        removed = True
                        break
                if not removed:
                    # Bỏ từ cuối
                    active.pop()
            else:
                break   # network error, không retry

    if data is None or 'hourly' not in data:
        return pd.DataFrame()

    hourly = data['hourly']
    times  = pd.to_datetime(hourly.get('time', []))
    if len(times) == 0:
        return pd.DataFrame()

    df_h = pd.DataFrame({'datetime': times})
    for v in active:
        if v in hourly:
            df_h[v] = hourly[v]

    # Aggregate hourly → daily mean
    df_h['date'] = df_h['datetime'].dt.date
    agg_cols = [c for c in active if c in df_h.columns]
    if not agg_cols:
        return pd.DataFrame()

    df_daily = (df_h.groupby('date')[agg_cols]
                .mean()
                .reset_index()
                .rename(columns={'date': 'datetime'}))
    df_daily['datetime'] = pd.to_datetime(df_daily['datetime'])

    # Rename sang tên chuẩn
    rename_map = {
        'cloud_cover_low'         : 'cloudcover_low',
        'cloud_cover_mid'         : 'cloudcover_mid',
        'cloud_cover_high'        : 'cloudcover_high',
        'visibility'              : 'visibility',
        'soil_temperature_0cm'    : 'soil_temperature_0cm',
        'soil_moisture_0_to_1cm'  : 'soil_moisture_0_1cm',
        'wind_u_component_10m'    : 'wind_u_component_10m',
        'wind_v_component_10m'    : 'wind_v_component_10m',
    }
    df_daily = df_daily.rename(columns=rename_map)
    return df_daily


def fetch_hourly_full(lat: float, lon: float,
                      start_date: str, end_date: str,
                      timezone: str = 'Asia/Bangkok') -> pd.DataFrame:
    """
    Kéo 20 biến HOURLY từ Open-Meteo Archive API, sau đó resample → daily mean/sum.

    Mục đích: đảm bảo live pipeline (predict_future_today) có dữ liệu đầu vào
    nhất quán với CSV gốc (oiko_hue_2015_to_2025.csv):
        CSV gốc:  24 hàng/ngày (hourly) → resample D → mean → 1 hàng/ngày
        Live API: 24 giá trị/ngày (hourly) → resample D → mean → 1 hàng/ngày
        ⟹ Giá trị số bằng nhau cho cùng ngày, pipeline nhất quán.

    Aggregate rules:
        - Hầu hết biến: mean của 24 giờ
        - precipitation: sum (tổng lượng mưa cả ngày)
        - wind_gusts_10m: max (giật tối đa cả ngày)

    Nếu lỗi → trả về DataFrame rỗng (caller sẽ fallback về fetch_enriched_daily).
    """
    active = list(ARCHIVE_HOURLY_FULL_VARS)
    data   = None

    for _ in range(len(ARCHIVE_HOURLY_FULL_VARS) + 1):
        if not active:
            break
        url = _build_hourly_url(lat, lon, start_date, end_date, active, timezone)
        try:
            data = _try_fetch_url(url)
            break
        except OpenMeteoError as e:
            err = str(e).lower()
            if "400" in err or "bad request" in err:
                removed = False
                for v in list(active):
                    if v.lower() in err:
                        active.remove(v)
                        removed = True
                        break
                if not removed:
                    active.pop()
            else:
                break

    if data is None or 'hourly' not in data:
        return pd.DataFrame()

    hourly = data['hourly']
    times  = pd.to_datetime(hourly.get('time', []))
    if len(times) == 0:
        return pd.DataFrame()

    # Xây dựng DataFrame hourly (24 hàng/ngày)
    df_h = pd.DataFrame({'datetime': times})
    for v in active:
        if v in hourly:
            df_h[v] = pd.to_numeric(hourly[v], errors='coerce')

    df_h['_date'] = df_h['datetime'].dt.date

    # Aggregate từng biến: mean / sum / max
    agg_dict = {}
    for v in active:
        if v not in df_h.columns:
            continue
        if v in HOURLY_SUM_VARS:
            agg_dict[v] = 'sum'
        elif v in HOURLY_MAX_VARS:
            agg_dict[v] = 'max'
        else:
            agg_dict[v] = 'mean'

    if not agg_dict:
        return pd.DataFrame()

    df_daily = (df_h.groupby('_date')
                .agg(agg_dict)
                .reset_index()
                .rename(columns={'_date': 'datetime'}))
    df_daily['datetime'] = pd.to_datetime(df_daily['datetime'])

    # Rename tên API → tên chuẩn model
    df_daily = df_daily.rename(columns=HOURLY_FULL_COL_MAP)

    # Fix relative_humidity: nếu ở dạng 0–1 thì nhân 100
    if 'relative_humidity' in df_daily.columns:
        if df_daily['relative_humidity'].max() <= 1.5:
            df_daily['relative_humidity'] = df_daily['relative_humidity'] * 100.0

    # Tính dewpoint từ Magnus nếu API không trả về (fallback)
    if 'dewpoint_temperature' not in df_daily.columns and 'temperature' in df_daily.columns:
        t  = df_daily['temperature']
        rh = df_daily.get('relative_humidity', pd.Series(75, index=df_daily.index))
        df_daily['dewpoint_temperature'] = t - ((100.0 - rh.clip(1, 100)) / 5.0)

    print(f"     fetch_hourly_full: {len(df_daily)} ngày | "
          f"{len([c for c in HOURLY_FULL_COL_MAP.values() if c in df_daily.columns])}/20 biến OK")
    return df_daily


def fetch_enriched_daily(lat: float, lon: float,
                         start_date: str, end_date: str,
                         timezone: str = 'Asia/Bangkok') -> pd.DataFrame:
    """
    Lấy dữ liệu DAILY đầy đủ 22 biến từ Open-Meteo Archive API.

    Chiến lược 2 bước:
      1. Daily API  → 10 biến gốc + radiation sums (direct/diffuse/shortwave)
      2. Hourly API → aggregate daily cho 8 biến chỉ có ở hourly:
           cloudcover_low/mid/high, visibility, soil_temperature_0cm,
           soil_moisture_0_1cm, wind_u/v_component_10m
      Bước 2 thất bại → fallback _add_derived_cols tự ước tính.
    """
    # ── BƯỚC 1: Daily API ──────────────────────────────────────────────────────
    active_vars = list(ARCHIVE_DAILY_VARS)
    data = None
    last_err = ""

    for _ in range(len(ARCHIVE_DAILY_VARS) + 1):
        if not active_vars:
            raise OpenMeteoError(f"Đã thử hết biến daily, vẫn lỗi: {last_err}")
        url = _build_archive_url(lat, lon, start_date, end_date, active_vars, timezone)
        try:
            data = _try_fetch_url(url)
            break
        except OpenMeteoError as e:
            last_err = str(e)
            err_str  = last_err.lower()
            if "400" in err_str or "bad request" in err_str:
                removed = False
                for v in list(active_vars):
                    if v.lower() in err_str:
                        print(f"     -> Bỏ biến daily lỗi: {v}")
                        active_vars.remove(v)
                        removed = True
                        break
                if not removed:
                    # Ưu tiên bỏ các biến phụ trước
                    for drop in ["precipitation_hours", "diffuse_radiation_sum",
                                 "direct_radiation_sum", "shortwave_radiation_sum",
                                 "cloud_cover_mean", "uv_index_max", "wind_gusts_10m_max"]:
                        if drop in active_vars:
                            print(f"     -> 400 không rõ, thử bỏ: {drop}")
                            active_vars.remove(drop)
                            removed = True
                            break
                    if not removed:
                        raise
            else:
                raise

    if data is None or 'daily' not in data:
        raise OpenMeteoError(f"Archive daily API không trả về 'daily'. Lỗi: {last_err}")

    daily = data['daily']
    df = pd.DataFrame({'datetime': pd.to_datetime(daily['time'])})

    # Map các biến daily chuẩn
    for api_var, col_name in ARCHIVE_COL_MAP.items():
        df[col_name] = daily.get(api_var, None)

    # Lưu cột phụ để tính derived
    df['_precip_hours']  = daily.get('precipitation_hours', 0)
    df['_shortwave']     = daily.get('shortwave_radiation_sum', None)
    df['_direct_rad']    = daily.get('direct_radiation_sum', None)
    df['_diffuse_rad']   = daily.get('diffuse_radiation_sum', None)

    # ── BƯỚC 2: Hourly API → aggregate daily ──────────────────────────────────
    print(f"     -> Fetch hourly (8 biến) cho {start_date}→{end_date}...", end="", flush=True)
    df_hourly = _fetch_hourly_aggregate(lat, lon, start_date, end_date, timezone)
    if len(df_hourly) > 0:
        df = df.merge(df_hourly, on='datetime', how='left')
        found = [c for c in ['cloudcover_low','cloudcover_mid','cloudcover_high',
                              'visibility','soil_temperature_0cm','soil_moisture_0_1cm',
                              'wind_u_component_10m','wind_v_component_10m']
                 if c in df.columns and df[c].notna().any()]
        print(f" OK ({len(found)} biến hourly)")
    else:
        print(" WARN: hourly fetch trống → sẽ ước tính từ derived")

    # Derive tất cả (điền fallback cho biến còn thiếu)
    df = _add_derived_cols(df)

    # Xóa cột phụ
    df = df.drop(columns=['_precip_hours', '_shortwave', '_direct_rad', '_diffuse_rad'],
                 errors='ignore')

    # precipitation_accumulated, weather condition, alerts
    df['precipitation_accumulated'] = df['precipitation'].fillna(0).cumsum()
    df[['weather_condition', 'weather_icon']] = df['weather_code'].apply(
        lambda c: pd.Series(map_weather_code(c))
    )
    alert_df = df.apply(lambda r: pd.Series(get_weather_alerts(r.to_dict())), axis=1)
    df = pd.concat([df, alert_df], axis=1)

    df = df.dropna(subset=['temperature']).reset_index(drop=True)
    if len(df) == 0:
        raise OpenMeteoError(f"Archive API rỗng cho {start_date} → {end_date}.")
    return df


# ─── FORECAST API (cho live data) ────────────────────────────────────────────

FORECAST_DAILY_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_direction_10m_dominant",
    "precipitation_sum",
    "precipitation_probability_mean",
    "cloud_cover_mean",
    "pressure_msl_mean",
    "wind_gusts_10m_max",
    "uv_index_max",
    "weather_code",
    # Radiation sums (có trong forecast daily)
    "shortwave_radiation_sum",
    "direct_radiation_sum",
    "diffuse_radiation_sum",
    # Các biến cloud low/mid/high, visibility, soil, wind_u/v
    # KHÔNG CÓ trong forecast daily → sẽ fetch hourly rồi aggregate
]

# Hourly vars cho forecast live (giống archive)
FORECAST_HOURLY_VARS = ARCHIVE_HOURLY_VARS

FORECAST_COL_MAP = {
    "temperature_2m_mean"            : "temperature",
    "relative_humidity_2m_mean"      : "relative_humidity",
    "wind_speed_10m_mean"            : "wind_speed",
    "wind_direction_10m_dominant"    : "wind_direction",
    "precipitation_sum"              : "precipitation",
    "precipitation_probability_mean" : "precipitation_probability",
    "cloud_cover_mean"               : "cloud_cover",
    "pressure_msl_mean"              : "pressure",
    "wind_gusts_10m_max"             : "wind_gust",
    "uv_index_max"                   : "uv_index",
    "weather_code"                   : "weather_code",
}


def fetch_enriched_live(lat: float, lon: float,
                        days_back: int = 540,
                        timezone: str = 'Asia/Bangkok') -> pd.DataFrame:
    """
    Kéo ~days_back ngày dữ liệu 22 biến gần đây cho live pipeline.

    Dùng fetch_hourly_full (20 biến hourly → resample daily mean/sum):
        - Nhất quán với CSV gốc: cả hai đều là mean của 24 giờ
        - 5 biến gốc giống CSV: temperature, dewpoint, humidity, wind_speed, wind_dir
        - 15 biến bổ sung: pressure, cloud_cover, wind_gust, radiation, soil, v.v.
        - Fallback về fetch_enriched_daily nếu hourly fetch thất bại

    + Bù 5 ngày cuối bằng Forecast API (daily) vì Archive giới hạn today-5.
    """
    import time as _time

    today     = datetime.now().date()
    arc_end   = today - timedelta(days=5)
    arc_start = today - timedelta(days=days_back)
    chunks    = []
    CHUNK     = 365

    print(f"   Fetch Hourly→Daily: {arc_start} → {arc_end}  (giống CSV gốc 24h/ngày)")
    current = arc_start
    while current <= arc_end:
        chunk_end = min(current + timedelta(days=CHUNK - 1), arc_end)
        print(f"   → {current} → {chunk_end}", end="", flush=True)
        try:
            # Ưu tiên: fetch_hourly_full (20 biến, giống CSV gốc)
            df_chunk = fetch_hourly_full(
                lat, lon,
                current.strftime('%Y-%m-%d'),
                chunk_end.strftime('%Y-%m-%d'),
                timezone=timezone
            )
            if len(df_chunk) == 0:
                raise OpenMeteoError("hourly_full rỗng")

            # Thêm uv_index từ daily API (hourly không có uv_index)
            try:
                uv_url = _build_archive_url(
                    lat, lon,
                    current.strftime('%Y-%m-%d'),
                    chunk_end.strftime('%Y-%m-%d'),
                    ["uv_index_max", "weather_code"],
                    timezone
                )
                uv_data = _try_fetch_url(uv_url)
                if 'daily' in uv_data:
                    uv_df = pd.DataFrame({
                        'datetime'    : pd.to_datetime(uv_data['daily']['time']),
                        'uv_index'    : uv_data['daily'].get('uv_index_max', None),
                        'weather_code': uv_data['daily'].get('weather_code', None),
                    })
                    df_chunk = df_chunk.merge(uv_df, on='datetime', how='left')
            except Exception:
                pass  # uv_index sẽ được ước tính trong _add_derived_cols

            # Thêm derived cols (dewpoint, precip_prob, fallback cho biến còn thiếu)
            df_chunk = _add_derived_cols(df_chunk)
            df_chunk['precipitation_accumulated'] = df_chunk['precipitation'].fillna(0).cumsum()

            if 'weather_code' in df_chunk.columns:
                df_chunk[['weather_condition', 'weather_icon']] = df_chunk['weather_code'].apply(
                    lambda c: pd.Series(map_weather_code(c))
                )
            alert_df = df_chunk.apply(lambda r: pd.Series(get_weather_alerts(r.to_dict())), axis=1)
            df_chunk = pd.concat([df_chunk, alert_df], axis=1)

            chunks.append(df_chunk)
            print(f" OK ({len(df_chunk)}d | {len(df_chunk.columns)} cols)")

        except Exception as e:
            # Fallback: fetch_enriched_daily
            print(f" WARN hourly: {e} → fallback daily", end="", flush=True)
            try:
                df_chunk = fetch_enriched_daily(
                    lat, lon,
                    current.strftime('%Y-%m-%d'),
                    chunk_end.strftime('%Y-%m-%d'),
                    timezone=timezone
                )
                chunks.append(df_chunk)
                print(f" OK fallback ({len(df_chunk)}d)")
            except OpenMeteoError as e2:
                print(f" WARN fallback: {e2}")

        _time.sleep(0.3)
        current = chunk_end + timedelta(days=1)

    # Bù 5 ngày cuối bằng Forecast API (daily) — Archive không có today-4 → today
    vars_param = ",".join(FORECAST_DAILY_VARS)
    url = (f"https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}"
           f"&daily={vars_param}"
           f"&past_days=5&forecast_days=1"
           f"&timezone={timezone}")
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if 'daily' in data:
            daily = data['daily']
            df_fc = pd.DataFrame({'datetime': pd.to_datetime(daily['time'])})
            for api_var, col_name in FORECAST_COL_MAP.items():
                df_fc[col_name] = daily.get(api_var, None)
            df_fc['_shortwave']   = daily.get('shortwave_radiation_sum', None)
            df_fc['_direct_rad']  = daily.get('direct_radiation_sum', None)
            df_fc['_diffuse_rad'] = daily.get('diffuse_radiation_sum', None)
            df_fc = _add_derived_cols(df_fc)
            df_fc = df_fc.drop(columns=['_shortwave', '_direct_rad', '_diffuse_rad'],
                               errors='ignore')
            df_fc['precipitation_accumulated'] = df_fc['precipitation'].fillna(0).cumsum()
            df_fc[['weather_condition', 'weather_icon']] = df_fc['weather_code'].apply(
                lambda c: pd.Series(map_weather_code(c))
            )
            alert_df = df_fc.apply(lambda r: pd.Series(get_weather_alerts(r.to_dict())), axis=1)
            df_fc = pd.concat([df_fc, alert_df], axis=1)
            chunks.append(df_fc)
            print(f"   Forecast API bù gap: OK ({len(df_fc)}d)")
    except Exception as e:
        print(f"   Forecast API WARN: {e}")

    if not chunks:
        raise OpenMeteoError("Không lấy được dữ liệu live.")

    df = (pd.concat(chunks, ignore_index=True)
            .drop_duplicates(subset='datetime')
            .sort_values('datetime')
            .reset_index(drop=True))
    df['datetime'] = pd.to_datetime(df['datetime']).dt.normalize()

    # Chỉ giữ đến hôm nay
    today_ts = pd.Timestamp(today)
    df = df[df['datetime'] <= today_ts].reset_index(drop=True)

    # Fill NaN cho tất cả biến
    all_weather_cols = [
        'temperature', 'dewpoint_temperature', 'relative_humidity',
        'wind_speed', 'wind_direction', 'precipitation',
        'precipitation_probability', 'cloud_cover', 'pressure',
        'wind_gust', 'uv_index',
        'shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
        'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
        'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
        'wind_u_component_10m', 'wind_v_component_10m',
    ]
    for col in all_weather_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].interpolate(method='linear').ffill().bfill()
            if df[col].isna().any():
                med = df[col].median()
                df[col] = df[col].fillna(med if not np.isnan(med) else 0.0)

    return df


# ─── TƯƠNG THÍCH NGƯỢC ───────────────────────────────────────────────────────

def fetch_daily_archive(lat, lon, start_date, end_date, timezone='Asia/Bangkok'):
    url = (f"https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}"
           f"&start_date={start_date}&end_date={end_date}"
           f"&daily=temperature_2m_mean&timezone={timezone}")
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        raise OpenMeteoError(f"fetch_daily_archive failed: {e}")
    if 'daily' not in data or 'temperature_2m_mean' not in data['daily']:
        raise OpenMeteoError("Archive API missing temperature_2m_mean")
    df = pd.DataFrame({
        'datetime':           pd.to_datetime(data['daily']['time']),
        'temperature (degC)': data['daily']['temperature_2m_mean'],
    }).dropna(subset=['temperature (degC)'])
    if len(df) == 0:
        raise OpenMeteoError(f"Archive API empty for {start_date}->{end_date}.")
    return df


def fetch_open_meteo_forecast(lat, lon, hours=30, timezone='Asia/Bangkok'):
    n_days = max(hours, 24)
    today  = datetime.now().date()
    ae     = today - timedelta(days=5)
    as_    = ae - timedelta(days=n_days + 10)
    rows   = []
    try:
        rows.append(fetch_daily_archive(lat, lon, as_.strftime('%Y-%m-%d'),
                                        ae.strftime('%Y-%m-%d'), timezone))
    except Exception:
        pass
    try:
        url = (f"https://api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               f"&daily=temperature_2m_mean&past_days=10&forecast_days=7"
               f"&timezone={timezone}")
        resp = requests.get(url, timeout=15)
        data = resp.json()
        if 'daily' in data:
            rows.append(pd.DataFrame({
                'datetime':           pd.to_datetime(data['daily']['time']),
                'temperature (degC)': data['daily']['temperature_2m_mean'],
            }).dropna(subset=['temperature (degC)']))
    except Exception:
        pass
    if not rows:
        raise OpenMeteoError("Cannot fetch forecast data.")
    df = (pd.concat(rows, ignore_index=True)
            .drop_duplicates(subset='datetime')
            .sort_values('datetime')
            .tail(n_days).reset_index(drop=True))
    return df


def fetch_monthly_mean_temperature(lat, lon, start_date, end_date, timezone='Asia/Bangkok'):
    url = (f"https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}"
           f"&start_date={start_date}&end_date={end_date}"
           f"&daily=temperature_2m_mean&timezone={timezone}")
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
        df = pd.DataFrame({
            'datetime':         pd.to_datetime(data['daily']['time']),
            'temperature_mean': data['daily']['temperature_2m_mean'],
        }).dropna()
        df = df.set_index('datetime').resample('MS')['temperature_mean'].mean().reset_index()
        return df
    except Exception as e:
        raise OpenMeteoError(f"fetch_monthly_mean_temperature failed: {e}")


# ─── FETCH RESEARCH (tương thích ngược, gọi fetch_enriched_daily) ────────────

RESEARCH_DAILY_VARS = ARCHIVE_DAILY_VARS  # alias


def fetch_research_daily(lat: float, lon: float,
                          start_date: str, end_date: str,
                          timezone: str = 'Asia/Bangkok') -> pd.DataFrame:
    """
    Tương thích ngược — gọi fetch_enriched_daily (đã có đầy đủ biến mới).
    """
    return fetch_enriched_daily(lat, lon, start_date, end_date, timezone)


if __name__ == '__main__':
    LAT, LON = 16.4697, 107.5859
    print("Test fetch_enriched_daily 2025-01-02 -> 2025-01-10 ...")
    try:
        df = fetch_enriched_daily(LAT, LON, '2025-01-02', '2025-01-10')
        print(f"OK: {len(df)} rows")
        new_cols = ['shortwave_radiation', 'direct_radiation', 'diffuse_radiation',
                    'cloudcover_low', 'cloudcover_mid', 'cloudcover_high',
                    'visibility', 'soil_temperature_0cm', 'soil_moisture_0_1cm',
                    'wind_u_component_10m', 'wind_v_component_10m']
        show_cols = ['datetime', 'temperature', 'pressure'] + [c for c in new_cols if c in df.columns]
        print(df[show_cols].to_string())
    except Exception as e:
        print(f"ERR: {e}")