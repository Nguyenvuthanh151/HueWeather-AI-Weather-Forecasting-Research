"""
Benchmark LSTM monthly predictions vs Open-Meteo monthly means.
Compatible with older scikit-learn (NO squared=False).

⚠️ QUAN TRỌNG: 
- Open-Meteo CHỈ có dữ liệu LỊCH SỬ, không có dữ liệu tương lai
- Script này chỉ so sánh trên TEST SET (dữ liệu trong quá khứ)
- Để dự báo tương lai, sử dụng LSTM model hoặc Open-Meteo Forecast API (16 ngày)
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import load_model

from weather_api import fetch_monthly_mean_temperature, fetch_future_monthly_forecast
from train_monthly import load_and_prepare_monthly, create_sequences

# ===================== CONFIG =====================
MODEL_DIR = 'model'
CSV_PATH = 'data/oiko_hue_2015_2025.csv'
LAT, LON = 16.4697, 107.5859  # Huế
SEQ_LEN = 24
# =================================================

print("="*80)
print("🔬 BENCHMARK: LSTM vs Open-Meteo API")
print("="*80)

# ===================== LOAD DATA ==================
monthly = load_and_prepare_monthly(CSV_PATH)
monthly['datetime'] = pd.to_datetime(monthly['datetime'])

series = monthly['temperature (degC)'].values
print(f"\n✅ Đã load {len(monthly)} tháng từ {monthly['datetime'].min().date()} → {monthly['datetime'].max().date()}")
# =================================================

# ===================== LOAD MODEL =================
model = load_model(os.path.join(MODEL_DIR, 'lstm_monthly_temp.keras'))
scaler_X = joblib.load(os.path.join(MODEL_DIR, 'scaler_X_monthly.pkl'))
scaler_y = joblib.load(os.path.join(MODEL_DIR, 'scaler_y_monthly.pkl'))
print("✅ Đã load model và scalers")
# =================================================

# ===================== CREATE SEQUENCES ===========
X_all, y_all = create_sequences(series, seq_len=SEQ_LEN)

n_total = len(series)
n_test = int(n_total * 0.20)
train_end = n_total - n_test

pred_indices = [i + SEQ_LEN for i in range(len(X_all))]
test_idx = [i for i, idx in enumerate(pred_indices) if idx >= train_end]

X_test = X_all[test_idx]
y_test = y_all[test_idx]

print(f"✅ Đã tạo {len(test_idx)} samples cho TEST set")
# =================================================

# ===================== SCALE ======================
X_test_s = scaler_X.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)
# =================================================

# ===================== PREDICT ====================
y_pred_s = model.predict(X_test_s, verbose=0)
y_pred = scaler_y.inverse_transform(y_pred_s)
print("✅ Đã predict bằng LSTM model")
# =================================================

# ===================== DATETIME ===================
dates_test = monthly.loc[
    [pred_indices[i] for i in test_idx],
    'datetime'
].dt.to_period('M').dt.to_timestamp()
# =================================================

# ===================== LSTM METRICS ===============
mse_l = mean_squared_error(y_test, y_pred)
rmse_l = float(np.sqrt(mse_l))
mae_l = mean_absolute_error(y_test, y_pred)
r2_l = r2_score(y_test, y_pred)

print(f"\n📊 LSTM Metrics (TEST set):")
print(f"   RMSE: {rmse_l:.4f}°C")
print(f"   MAE:  {mae_l:.4f}°C")
print(f"   R²:   {r2_l:.4f}")
# =================================================

# ===================== API COMPARISON (HISTORICAL) =============
print("\n🌐 Fetching Open-Meteo HISTORICAL data cho TEST set...")

# Xác định thời gian test set (phải là QUÁNG KHỨ)
start = dates_test.iloc[0].strftime('%Y-%m-%d')
end = dates_test.iloc[-1].strftime('%Y-%m-%d')

# Kiểm tra xem có phải dữ liệu quá khứ không
from datetime import datetime, timedelta
end_date = datetime.strptime(end, '%Y-%m-%d')
today = datetime.now()

if end_date > today - timedelta(days=5):
    print(f"⚠️ CẢNH BÁO: Test set có dữ liệu quá gần hiện tại ({end})")
    print(f"   Open-Meteo Archive API chỉ có dữ liệu đến ~5 ngày trước")
    print(f"   Sẽ điều chỉnh end date về {(today - timedelta(days=10)).strftime('%Y-%m-%d')}")
    end = (today - timedelta(days=10)).strftime('%Y-%m-%d')

try:
    api_monthly = fetch_monthly_mean_temperature(LAT, LON, start, end)
    api_monthly['datetime'] = pd.to_datetime(api_monthly['datetime'])
    api_monthly['month'] = api_monthly['datetime'].dt.to_period('M')

    df_test = pd.DataFrame({
        'month': dates_test.dt.to_period('M'),
        'y_true': y_test.flatten(),
        'y_pred_lstm': y_pred.flatten()
    })

    df_test = df_test.merge(
        api_monthly[['month', 'temperature_mean']],
        on='month',
        how='left'
    ).rename(columns={'temperature_mean': 'y_api'})
    
    print(f"✅ Đã fetch {api_monthly['month'].nunique()} tháng từ Open-Meteo")

except Exception as e:
    print(f'⚠️ API failed: {e}')
    df_test = pd.DataFrame({
        'month': dates_test.dt.to_period('M'),
        'y_true': y_test.flatten(),
        'y_pred_lstm': y_pred.flatten(),
        'y_api': np.nan
    })
# =================================================

# ===================== API METRICS ================
mask = df_test['y_api'].notna()
if mask.sum() > 0:
    mse_api = mean_squared_error(df_test.loc[mask, 'y_true'],
                                 df_test.loc[mask, 'y_api'])
    rmse_api = float(np.sqrt(mse_api))
    mae_api = mean_absolute_error(df_test.loc[mask, 'y_true'],
                                  df_test.loc[mask, 'y_api'])
    r2_api = r2_score(df_test.loc[mask, 'y_true'],
                      df_test.loc[mask, 'y_api'])
    
    print(f"\n📊 Open-Meteo API Metrics (TEST set):")
    print(f"   RMSE: {rmse_api:.4f}°C")
    print(f"   MAE:  {mae_api:.4f}°C")
    print(f"   R²:   {r2_api:.4f}")
else:
    rmse_api = mae_api = r2_api = None
    print("\n⚠️ Không có dữ liệu API để so sánh")
# =================================================

# ===================== FUTURE FORECAST COMPARISON =============
print("\n\n🔮 BONUS: So sánh DỰ BÁO TƯƠNG LAI")
print("="*80)

try:
    # Dự báo tháng tiếp theo bằng LSTM
    last_window = series[-SEQ_LEN:]
    last_window_s = scaler_X.transform(last_window.reshape(-1, 1)).reshape(1, SEQ_LEN, 1)
    lstm_forecast_s = model.predict(last_window_s, verbose=0)
    lstm_forecast = scaler_y.inverse_transform(lstm_forecast_s)[0, 0]
    
    last_month = monthly['datetime'].iloc[-1]
    next_month_start = (last_month + pd.offsets.MonthBegin(1)).date()
    
    print(f"\n📅 Tháng dự báo: {next_month_start}")
    print(f"🤖 LSTM forecast: {lstm_forecast:.2f}°C")
    
    # Dự báo bằng Open-Meteo Forecast API
    try:
        api_forecast = fetch_future_monthly_forecast(LAT, LON, n_months=1)
        api_forecast_temp = api_forecast['temperature_mean_forecast'].iloc[0]
        print(f"🌐 Open-Meteo forecast (ước lượng từ 16 ngày): {api_forecast_temp:.2f}°C")
        print(f"📊 Chênh lệch: {abs(lstm_forecast - api_forecast_temp):.2f}°C")
        
        future_comparison = {
            'forecast_month': str(next_month_start),
            'lstm_forecast': float(lstm_forecast),
            'api_forecast': float(api_forecast_temp),
            'difference': float(abs(lstm_forecast - api_forecast_temp))
        }
    except Exception as e:
        print(f"⚠️ Không thể fetch forecast từ API: {e}")
        future_comparison = {
            'forecast_month': str(next_month_start),
            'lstm_forecast': float(lstm_forecast),
            'api_forecast': None,
            'difference': None
        }
        
except Exception as e:
    print(f"❌ Lỗi khi tạo forecast: {e}")
    future_comparison = None
# =================================================

# ===================== SAVE =======================
results = {
    'lstm': {'rmse': rmse_l, 'mae': mae_l, 'r2': r2_l},
    'api': {
        'rmse': rmse_api,
        'mae': mae_api,
        'r2': r2_api
    },
    'n_test_samples': int(len(df_test)),
    'test_date_range': {
        'start': str(dates_test.iloc[0].date()),
        'end': str(dates_test.iloc[-1].date())
    },
    'future_forecast': future_comparison,
    'note': 'Open-Meteo API chỉ có dữ liệu lịch sử. Forecast chỉ có 16 ngày.'
}

joblib.dump(df_test, os.path.join(MODEL_DIR, 'benchmark_test_table.pkl'))

with open(os.path.join(MODEL_DIR, 'benchmark_results.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
# =================================================

# ===================== PRINT ======================
print("\n\n📊 TỔNG KẾT BENCHMARK")
print("="*80)
print(f"LSTM → RMSE: {rmse_l:.4f}, MAE: {mae_l:.4f}, R²: {r2_l:.4f}")

if rmse_api is not None:
    print(f"API  → RMSE: {rmse_api:.4f}, MAE: {mae_api:.4f}, R²: {r2_api:.4f}")
    
    # So sánh
    if rmse_l < rmse_api:
        print("\n✅ LSTM tốt hơn Open-Meteo API!")
    elif rmse_l > rmse_api:
        print("\n⚠️ Open-Meteo API tốt hơn LSTM")
    else:
        print("\n➡️ LSTM và API có hiệu suất tương đương")
else:
    print("API  → Không có dữ liệu")

print('\n✅ Đã lưu:')
print(' - model/benchmark_test_table.pkl')
print(' - model/benchmark_results.json')

print("\n💡 LƯU Ý:")
print("   - Open-Meteo API CHỈ có dữ liệu lịch sử (không dự báo)")
print("   - Để dự báo tương lai: dùng LSTM hoặc Open-Meteo Forecast (16 ngày)")
print("   - Benchmark này CHỈ đánh giá trên TEST set (dữ liệu quá khứ)")
# =================================================