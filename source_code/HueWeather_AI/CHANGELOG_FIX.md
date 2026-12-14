# CHANGELOG — HueWeather AI Fix

## Các thay đổi chính

### 1. Fix datetime: `object` → `datetime64`
```python
df['datetime'] = pd.to_datetime(df['datetime'])
```
Áp dụng trong: `Data_cleaner.py`, `data_merge_api.py`, `train_monthly.py`

---

### 2. Giữ đúng 10 biến input (xóa `precipitation_probability`)
```
temperature, dewpoint_temperature, relative_humidity,
wind_speed, wind_direction, wind_gust, cloud_cover, pressure, uv_index, precipitation
```

**Xóa các cột:**
```
weather_icon, weather_condition, precipitation_probability, precipitation_accumulated
```

---

### 3. Time Features
```python
df["year"]      = df["datetime"].dt.year
df["month"]     = df["datetime"].dt.month
df["day"]       = df["datetime"].dt.day
df["dayofyear"] = df["datetime"].dt.dayofyear
df["season"]    = ...  # 1=Xuân, 2=Hè, 3=Thu, 4=Đông
```

---

### 4. Lag & Rolling Features
```python
df["temp_lag1"]  = df["temperature"].shift(1)
df["temp_lag2"]  = df["temperature"].shift(2)
df["temp_lag3"]  = df["temperature"].shift(3)
df["temp_roll3"] = df["temperature"].rolling(3).mean()
df["temp_roll7"] = df["temperature"].rolling(7).mean()

df["precip_lag1"]  = df["precipitation"].shift(1)
df["precip_lag2"]  = df["precipitation"].shift(2)
df["precip_roll3"] = df["precipitation"].rolling(3).mean()
df["precip_roll7"] = df["precipitation"].rolling(7).mean()

df["wind_lag1"]  = df["wind_speed"].shift(1)
df["wind_roll3"] = df["wind_speed"].rolling(3).mean()
```

---

### 5. Split 70% / 15% / 15% (thay vì 90/10)
```
Train : 70%  (2015-01-01 → ~2022-01-01)
Val   : 15%  (~2022-01-01 → ~2023-07-01)
Test  : 15%  (~2023-07-01 → 2025-01-01)
```
**IQR outlier capping: bound tính trên TRAIN, apply lên val + test (không data leakage)**

---

### 6. Đánh giá Model
```python
y_pred = model.predict(X_test)

# MAE
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_test, y_pred)

# RMSE
from sklearn.metrics import mean_squared_error
import numpy as np
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# R2
from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)
```

---

### 7. Visualization
```python
import matplotlib.pyplot as plt
plt.plot(y_test, label="Real")
plt.plot(y_pred, label="Predict")
plt.legend()
plt.show()
```

---

### 8. Cấu trúc Dataset chuẩn (sau khi clean)
```
datetime, year, month, day, dayofyear, season
temperature, dewpoint_temperature, relative_humidity, pressure
wind_speed, wind_direction, wind_gust
cloud_cover, uv_index
precipitation
storm, heavy_rain, heatwave, lightning, flood_risk
temp_lag1, temp_lag2, temp_lag3, temp_roll3, temp_roll7
precip_lag1, precip_lag2, precip_roll3, precip_roll7
wind_lag1, wind_roll3
```

---

### 9. Research-level features (cần thêm vào API nếu nghiên cứu sâu)
```python
solar_radiation   # shortwave_radiation_sum từ Open-Meteo
visibility        # visibility_mean từ Open-Meteo
# soil_moisture   # chỉ dùng khi nghiên cứu lũ lụt
# rain_last_24h   # tính từ rolling sum precipitation
```
Dùng `weather_api.fetch_research_daily()` để lấy thêm các biến này.

---

### 10. Files đã sửa
| File | Thay đổi |
|------|----------|
| `Data_cleaner.py` | Fix datetime, add time features, lag/rolling, filter cols, split 70/15/15 |
| `data_merge_api.py` | Fix datetime, xóa cột thừa, add time + lag features, giữ 10 biến |
| `train_monthly.py` | Split 70/15/15, fix datetime, add features, MAE/RMSE eval, Real vs Predict plot |
| `weather_api.py` | Thêm `fetch_research_daily()` với solar_radiation + visibility |
