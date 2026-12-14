"""
Forecast the next month's mean temperature using the trained monthly LSTM model.
Optionally augment data with Open-Meteo recent months (since 2025).
So sánh với Open-Meteo Forecast API (nếu có).
"""
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import os
from train_monthly import load_and_prepare_monthly
from weather_api import fetch_monthly_mean_temperature, fetch_future_monthly_forecast

MODEL_DIR = 'model'
CSV_PATH = 'data/oiko_hue_2015_2025.csv'
LAT, LON = 16.4697, 107.5859
SEQ_LEN = 24

print("="*80)
print("🔮 DỰ BÁO THÁNG TIẾP THEO")
print("="*80)

# Load model & scalers
from tensorflow.keras.models import load_model
model = load_model(os.path.join(MODEL_DIR, 'lstm_monthly_temp.keras'))
scaler_X = joblib.load(os.path.join(MODEL_DIR, 'scaler_X_monthly.pkl'))
scaler_y = joblib.load(os.path.join(MODEL_DIR, 'scaler_y_monthly.pkl'))
print("✅ Đã load model và scalers")

monthly = load_and_prepare_monthly(CSV_PATH)
print(f"✅ Đã load {len(monthly)} tháng từ CSV")

# Optionally augment: fetch months from 2025 to present and append (non-destructive)
print("\n🌐 Đang augment dữ liệu từ Open-Meteo Archive API...")
try:
    start_aug = '2025-01-01'
    end_aug = datetime.today().strftime('%Y-%m-%d')
    aug = fetch_monthly_mean_temperature(LAT, LON, start_aug, end_aug)
    
    # merge/append only months not present
    aug_months = set(aug['datetime'].dt.to_period('M'))
    existing_months = set(monthly['datetime'].dt.to_period('M'))
    new_months = [m for m in aug['datetime'].dt.to_period('M') if m not in existing_months]
    
    if new_months:
        to_add = aug[aug['datetime'].dt.to_period('M').isin(new_months)]
        to_add = to_add.rename(columns={'temperature_mean': 'temperature (degC)'}).loc[:, ['datetime', 'temperature (degC)']]
        monthly = pd.concat([monthly, to_add]).sort_values('datetime').reset_index(drop=True)
        print(f"✅ Đã thêm {len(to_add)} tháng mới từ API ({to_add['datetime'].min().date()} → {to_add['datetime'].max().date()})")
    else:
        print("ℹ️ Không có tháng mới để thêm (dữ liệu đã cập nhật)")
        
except Exception as e:
    print(f'⚠️ Không thể fetch augmentation từ API: {e}')
    print('   → Tiếp tục với dữ liệu hiện có')

# Prepare last SEQ_LEN months window
series = monthly['temperature (degC)'].values
last_window = series[-SEQ_LEN:]

print(f"\n📊 Dữ liệu input (24 tháng gần nhất):")
print(f"   Từ: {monthly['datetime'].iloc[-SEQ_LEN].date()}")
print(f"   Đến: {monthly['datetime'].iloc[-1].date()}")
print(f"   Nhiệt độ TB: {last_window.mean():.2f}°C (Min: {last_window.min():.2f}, Max: {last_window.max():.2f})")

# Scale and predict with LSTM
last_window_s = scaler_X.transform(last_window.reshape(-1, 1)).reshape(1, SEQ_LEN, 1)
pred_s = model.predict(last_window_s, verbose=0)
lstm_pred = scaler_y.inverse_transform(pred_s)[0, 0]

# Next month label
last_month = monthly['datetime'].iloc[-1]
next_month_start = (last_month + pd.offsets.MonthBegin(1)).date()

print('\n' + "="*80)
print('🔮 DỰ BÁO THÁNG TIẾP THEO')
print("="*80)
print(f"📅 Tháng: {next_month_start}")
print(f"🤖 LSTM Forecast: {lstm_pred:.2f}°C")

# So sánh với Open-Meteo Forecast API
print("\n🌐 Đang fetch forecast từ Open-Meteo Forecast API...")
try:
    api_forecast_df = fetch_future_monthly_forecast(LAT, LON, n_months=1)
    api_pred = api_forecast_df['temperature_mean_forecast'].iloc[0]
    
    print(f"✅ Open-Meteo Forecast (ước lượng từ 16 ngày): {api_pred:.2f}°C")
    
    # So sánh
    diff = abs(lstm_pred - api_pred)
    print(f"\n📊 So sánh:")
    print(f"   LSTM: {lstm_pred:.2f}°C")
    print(f"   API:  {api_pred:.2f}°C")
    print(f"   Chênh lệch: {diff:.2f}°C ({(diff/lstm_pred*100):.1f}%)")
    
    if diff < 1.0:
        print("   ✅ Hai phương pháp dự báo khá tương đồng!")
    elif diff < 2.0:
        print("   ⚠️ Có chênh lệch nhẹ giữa hai phương pháp")
    else:
        print("   ⚠️ Chênh lệch đáng kể - nên xem xét thêm dữ liệu")
    
    # Context so với tháng trước
    last_month_temp = series[-1]
    lstm_change = lstm_pred - last_month_temp
    api_change = api_pred - last_month_temp
    
    print(f"\n📈 So với tháng trước ({last_month.date()}: {last_month_temp:.2f}°C):")
    print(f"   LSTM dự báo: {'+' if lstm_change > 0 else ''}{lstm_change:.2f}°C")
    print(f"   API dự báo:  {'+' if api_change > 0 else ''}{api_change:.2f}°C")
    
    forecast_result = {
        'month': str(next_month_start),
        'lstm_forecast': float(lstm_pred),
        'api_forecast': float(api_pred),
        'difference': float(diff),
        'last_month_temp': float(last_month_temp),
        'lstm_change': float(lstm_change),
        'api_change': float(api_change)
    }
    
except Exception as e:
    print(f"⚠️ Không thể fetch forecast từ API: {e}")
    print(f"   → Chỉ sử dụng LSTM forecast")
    
    last_month_temp = series[-1]
    lstm_change = lstm_pred - last_month_temp
    
    print(f"\n📈 So với tháng trước ({last_month.date()}: {last_month_temp:.2f}°C):")
    print(f"   Dự báo thay đổi: {'+' if lstm_change > 0 else ''}{lstm_change:.2f}°C")
    
    forecast_result = {
        'month': str(next_month_start),
        'lstm_forecast': float(lstm_pred),
        'api_forecast': None,
        'difference': None,
        'last_month_temp': float(last_month_temp),
        'lstm_change': float(lstm_change),
        'api_change': None
    }

# Save as artifact
joblib.dump(forecast_result, os.path.join(MODEL_DIR, 'next_month_forecast.pkl'))
print('\n✅ Đã lưu kết quả: model/next_month_forecast.pkl')

print("\n💡 LƯU Ý:")
print("   - LSTM dự báo dựa trên patterns học từ 10 năm lịch sử")
print("   - Open-Meteo Forecast chỉ có 16 ngày → ước lượng tháng có thể không chính xác")
print("   - Nên kết hợp cả hai phương pháp và context thực tế để ra quyết định")
print("="*80)