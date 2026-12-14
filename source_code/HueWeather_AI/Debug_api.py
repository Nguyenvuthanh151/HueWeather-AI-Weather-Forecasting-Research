"""
debug_api.py — Tim chinh xac ten bien pressure va cac bien khac
Chay: python debug_api.py
"""
import requests, time

LAT, LON = 16.4697, 107.5859
DATE_S, DATE_E = '2024-01-01', '2024-01-03'
TZ = 'Asia/Bangkok'
TIMEOUT = 60

def test(var_name, extra=""):
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={LAT}&longitude={LON}"
        f"&start_date={DATE_S}&end_date={DATE_E}"
        f"&daily=temperature_2m_mean,{var_name}"
        f"&timezone={TZ}"
    )
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code == 200:
            val = r.json()['daily'].get(var_name, ['?'])
            print(f"  OK   {var_name}: {val[0]}")
            return True
        else:
            reason = r.json().get('reason','?')
            print(f"  FAIL {var_name}: {reason}")
            return False
    except Exception as e:
        print(f"  EXC  {var_name}: {e}")
        return False

print("=" * 60)
print("TIM TEN BIEN CHINH XAC - OPEN METEO ARCHIVE API")
print("=" * 60)

print("\n[PRESSURE candidates]")
for v in ["pressure_msl", "pressure_msl_mean", "surface_pressure",
          "mean_sea_level_pressure", "pressure_surface",
          "pressure_2m_mean", "pressure_msl_max"]:
    test(v); time.sleep(0.5)

print("\n[WIND GUST candidates]")
for v in ["wind_gusts_10m_max", "wind_gusts_10m_mean",
          "wind_gusts_10m", "wind_gust_10m_max"]:
    test(v); time.sleep(0.5)

print("\n[PRECIPITATION HOURS]")
for v in ["precipitation_hours", "precipitation_duration_hours"]:
    test(v); time.sleep(0.5)

print("\n[CLOUD COVER]")
for v in ["cloud_cover_mean", "cloudcover_mean", "cloud_cover"]:
    test(v); time.sleep(0.5)

print("\n[UV INDEX]")
for v in ["uv_index_max", "uv_index_mean"]:
    test(v); time.sleep(0.5)

print("\n[SHORTWAVE]")
for v in ["shortwave_radiation_sum", "shortwave_radiation_mean"]:
    test(v); time.sleep(0.5)

print("\n" + "=" * 60)
print("XONG - Nhung bien 'OK' la dung, paste ket qua cho AI biet.")