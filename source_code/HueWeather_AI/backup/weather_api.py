import requests
import pandas as pd
from datetime import datetime, timedelta


class OpenMeteoError(Exception):
    pass


def fetch_open_meteo_forecast(lat: float, lon: float, hours: int = 24, timezone: str = 'auto') -> pd.DataFrame:
    """Fetch hourly forecast from Open-Meteo and map to FEATURE_COLS expected by the app.

    Returns a DataFrame with columns: ['datetime', 'temperature (degC)', 'dewpoint_temperature (degC)',
    'relative_humidity (0-1)', 'wind_speed (m/s)', 'wind_direction (deg)'] and at least `hours` rows.
    """
    if hours <= 0:
        raise ValueError("hours must be > 0")

    # Open-Meteo allows requesting forecast_days; request enough days to cover `hours`
    days = max(1, (hours + 23) // 24)

    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,relativehumidity_2m,dewpoint_2m,windspeed_10m,winddirection_10m"
        f"&forecast_days={days}&timezone={timezone}"
    )

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        raise OpenMeteoError(f"Open-Meteo request failed: {e}")

    if 'hourly' not in data or 'time' not in data['hourly']:
        raise OpenMeteoError("Open-Meteo response missing hourly/time data")

    hourly = data['hourly']
    df = pd.DataFrame(hourly)
    df['datetime'] = pd.to_datetime(df['time'])

    # Map columns to the FEATURE_COLS naming used in the project
    col_map = {
        'temperature_2m': 'temperature (degC)',
        'dewpoint_2m': 'dewpoint_temperature (degC)',
        'relativehumidity_2m': 'relative_humidity (0-1)',
        'windspeed_10m': 'wind_speed (m/s)',
        'winddirection_10m': 'wind_direction (deg)'
    }

    # Only keep columns we care about; some keys may be missing depending on the API
    for k, v in col_map.items():
        if k not in df.columns:
            # create a column of NaNs so downstream code doesn't break
            df[k] = pd.NA

    df = df[['datetime', 'temperature_2m', 'dewpoint_2m', 'relativehumidity_2m', 'windspeed_10m', 'winddirection_10m']]
    df = df.rename(columns=col_map)

    # Convert relative humidity from percent to 0-1
    if 'relative_humidity (0-1)' in df.columns:
        try:
            df['relative_humidity (0-1)'] = df['relative_humidity (0-1)'].astype(float) / 100.0
        except Exception:
            df['relative_humidity (0-1)'] = pd.to_numeric(df['relative_humidity (0-1)'], errors='coerce') / 100.0

    # slice to requested hours
    df = df.reset_index(drop=True)
    if len(df) < hours:
        # warn but return what's available
        return df

    return df.iloc[:hours].copy()


def fetch_monthly_mean_temperature(lat: float, lon: float, start_date: str, end_date: str, timezone: str = 'auto') -> pd.DataFrame:
    """
    Fetch HISTORICAL temperature data from Open-Meteo Archive API and return monthly mean temperature.
    
    ⚠️ QUAN TRỌNG: API này CHỈ cung cấp dữ liệu LỊCH SỬ, KHÔNG có dữ liệu tương lai.
    
    Args:
        lat, lon: Tọa độ địa lý
        start_date/end_date: 'YYYY-MM-DD' - CHỈ sử dụng ngày trong quá khứ
        timezone: múi giờ (mặc định 'auto')
    
    Returns:
        DataFrame với columns ['datetime' (MS), 'temperature_mean'] 
        trong đó datetime là đầu tháng (month start)
    """
    # Sử dụng Archive API cho dữ liệu lịch sử (từ 1940 đến ~5 ngày trước)
    url_archive = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=temperature_2m_mean&timezone={timezone}"
    )

    try:
        resp = requests.get(url_archive, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        if 'daily' in data and 'time' in data['daily'] and 'temperature_2m_mean' in data['daily']:
            df = pd.DataFrame(data['daily'])
            df['datetime'] = pd.to_datetime(df['time'])
            df = df[['datetime', 'temperature_2m_mean']].rename(columns={'temperature_2m_mean': 'temperature_mean'})
            
            # Loại bỏ các giá trị NaN
            df = df.dropna(subset=['temperature_mean'])
            
            # Aggregate thành dữ liệu tháng (month start)
            df = df.set_index('datetime').resample('MS').mean().reset_index()
            
            return df
    except Exception as e:
        raise OpenMeteoError(f"Open-Meteo archive request failed: {e}")


def fetch_future_monthly_forecast(lat: float, lon: float, n_months: int = 1, timezone: str = 'auto') -> pd.DataFrame:
    """
    Fetch FUTURE monthly temperature forecast từ Open-Meteo Forecast API.
    
    ⚠️ LƯU Ý: Forecast API của Open-Meteo chỉ có 16 ngày trong tương lai.
    Hàm này sẽ tính trung bình để ước lượng nhiệt độ tháng tiếp theo.
    
    Args:
        lat, lon: Tọa độ địa lý
        n_months: Số tháng muốn dự báo (tối đa 1 tháng do giới hạn API)
        timezone: múi giờ
    
    Returns:
        DataFrame với columns ['datetime' (MS), 'temperature_mean_forecast']
    """
    if n_months > 1:
        print("⚠️ Cảnh báo: Open-Meteo Forecast API chỉ có ~16 ngày. Chỉ có thể ước lượng 1 tháng.")
    
    # Fetch forecast data (16 ngày)
    url_forecast = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&daily=temperature_2m_mean"
        f"&forecast_days=16&timezone={timezone}"
    )
    
    try:
        resp = requests.get(url_forecast, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        if 'daily' not in data or 'time' not in data['daily']:
            raise OpenMeteoError("Open-Meteo forecast response missing daily/time data")
        
        df = pd.DataFrame(data['daily'])
        df['datetime'] = pd.to_datetime(df['time'])
        
        if 'temperature_2m_mean' not in df.columns:
            raise OpenMeteoError("No temperature_2m_mean found in forecast data")
        
        # Tính mean của tất cả 16 ngày để ước lượng nhiệt độ tháng tiếp theo
        next_month_temp = df['temperature_2m_mean'].mean()
        
        # Tạo datetime cho tháng tiếp theo
        today = datetime.now()
        if today.month == 12:
            next_month_date = datetime(today.year + 1, 1, 1)
        else:
            next_month_date = datetime(today.year, today.month + 1, 1)
        
        result_df = pd.DataFrame({
            'datetime': [next_month_date],
            'temperature_mean_forecast': [next_month_temp]
        })
        
        return result_df
        
    except Exception as e:
        raise OpenMeteoError(f"Open-Meteo future forecast request failed: {e}")


if __name__ == '__main__':
    # Demo: fetch dữ liệu lịch sử
    print('⚙️ Demo 1: Fetch dữ liệu lịch sử (2024-2025)')
    try:
        historical = fetch_monthly_mean_temperature(16.4697, 107.5859, '2024-01-01', '2025-01-31')
        print(historical)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
    
    print('\n⚙️ Demo 2: Fetch forecast cho tháng tiếp theo')
    try:
        forecast = fetch_future_monthly_forecast(16.4697, 107.5859, n_months=1)
        print(forecast)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
    
    print('\n⚙️ Demo 3: Fetch hourly forecast (72 giờ tiếp theo)')
    try:
        hourly = fetch_open_meteo_forecast(16.4697, 107.5859, hours=72)
        print(hourly.head(10))
    except Exception as e:
        print(f"❌ Lỗi: {e}")