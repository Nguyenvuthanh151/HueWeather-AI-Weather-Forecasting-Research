# HueWeather AI — Dự báo thời tiết Thành phố Huế bằng CNN-LSTM

Hệ thống dự báo thời tiết cho khu vực Huế (16.4697°N, 107.5859°E) dùng mô hình **CNN 1D + LSTM** đa đầu ra, kết hợp dữ liệu lịch sử Open-Meteo (2015–nay), feature engineering chuỗi thời gian và giao diện web Streamlit.

Dự án gồm 3 phần: **mã nguồn** (`source_code/HueWeather_AI/`), **báo cáo khoa học** (`report_latex/`) và **bài báo tham chiếu** (`reference/`).

## Kết quả chính

Mô hình CNN-LSTM 21 biến đầu vào → 6–7 biến đầu ra, chia dữ liệu theo thời gian 70/15/15 (không random split):

| Biến dự báo | RMSE | MAE | R² |
|---|---|---|---|
| Nhiệt độ (°C) | 1.39 | 1.10 | 0.82 |
| UV index | 0.95 | 0.77 | 0.64 |
| Tốc độ gió (km/h) | 0.82 | 0.59 | 0.35 |
| Lượng mưa (mm) | 7.70 | 5.08 | 0.33 |
| Hướng gió (°) | 66.1 | 50.3 | 0.18 |

Mô hình LSTM chuỗi tháng (24 tháng → tháng kế tiếp) đạt RMSE 0.88 °C, R² 0.93.

## Cấu trúc repo

```
Hue_CNN_LSTM_final_package/
├── report_latex/     # Báo cáo (.tex, .pdf 17 trang) + toàn bộ hình minh họa
├── reference/        # Bài báo khoa học đã duyệt (đối chiếu nội dung)
└── source_code/
    ├── HueWeather_AI/            # Mã nguồn đầy đủ (code, data, model, outputs)
    ├── HueWeather_AI.rar         # Bản nén gốc
    └── source_code_manifest.txt  # Danh sách file trong bản nén
```

Trong `source_code/HueWeather_AI/`:

```
app.py                    # Ứng dụng Streamlit (5 trang)
train_monthly.py          # Train CNN-LSTM đa đầu ra + ensemble
forecast_next_month.py    # Dự báo 1–90 ngày tiếp theo tính từ cuối CSV
predict_future_today.py   # Kéo dữ liệu live qua API → train → dự báo từ ngày mai
evaluate_with_baselines.py# Đánh giá vs baseline + walk-forward CV
data_merge_api.py         # CSV giờ → CSV ngày 22 biến
Data_cleaner.py           # Module làm sạch dữ liệu dùng chung
feature_pipeline.py       # Feature engineering dùng chung (lag/rolling/cyclic)
weather_api.py            # Tích hợp Open-Meteo (archive + forecast)
check_model_artifacts.py  # Kiểm tra toàn vẹn model/pkl
test_feature_pipeline.py  # Unit test cho feature pipeline
data/                     # CSV gốc (giờ), CSV ngày, dữ liệu live
model/                    # .keras, ensemble .pkl, scaler, metrics JSON
outputs/                  # Kết quả dự báo CSV/JSON + biểu đồ
```

## Pipeline

1. **Dữ liệu**: `data/oiko_hue_2015_to_2025.csv` (giờ, 5 biến gốc) → resample ngày → `data/oiko_hue_2015_2025.csv` (22 biến).
2. **Làm sạch & feature engineering**: ép kiểu datetime, time features + sin/cos, lag (1–30), rolling (mean/std/sum), pressure change, multi-horizon target (t+1, t+3, t+7, t+14, t+30), baseline climatology. Không dùng lookahead — mọi transform chỉ trên dữ liệu quá khứ.
3. **Train**: CNN 1D + LSTM (21 input → 6/7 output), loss MSE, early stopping; ensemble LightGBM/GBR; MC Dropout (30 lần) để ước lượng độ bất định.
4. **Dự báo**: recursive 1–90 ngày, có thể chạy từ CSV hoặc từ dữ liệu API thực đến hôm nay.
5. **Đánh giá**: RMSE, MAE, MAPE, R², Bias; Baseline Persistence & Climatology; walk-forward expanding-window CV; ROC/AUC và confusion matrix cho phân loại mưa.

## Bộ dữ liệu

| File | Nội dung |
|---|---|
| `data/oiko_hue_2015_to_2025.csv` | Dữ liệu giờ 2015–2025 (5 biến gốc) |
| `data/oiko_hue_2015_2025.csv` | Dữ liệu ngày 2015–2025, 22 biến sau merge |
| `data/live_training_data.csv` | CSV + dữ liệu API thực đến hiện tại (dùng cho dự báo tương lai) |

Nguồn: Open-Meteo Archive/Forecast API. Biến đầu vào = 10 biến khí tượng gốc (nhiệt độ, điểm sương, độ ẩm, gió, mưa, mây, áp suất, giật, UV) + 11 biến bổ sung (bức xạ, mây theo tầng, tầm nhìn, nhiệt độ/ẩm đất, thành phần gió u/v).

## Cài đặt & chạy

```bash
cd source_code/HueWeather_AI
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
streamlit run app.py                                # hoặc chạy RUN_APP.bat
```

Khuyến nghị Python 3.10–3.11 (tương thích TensorFlow ≥ 2.13). Ứng dụng mở tại `http://localhost:8501`.

Chạy pipeline bằng dòng lệnh:

```bash
python train_monthly.py                 # train + đánh giá
python forecast_next_month.py --days 30 # dự báo từ CSV
python predict_future_today.py --days 30
python evaluate_with_baselines.py       # đánh giá đầy đủ + biểu đồ
python test_feature_pipeline.py         # unit test
```

## Ghi chú

- Hai pipeline dự báo **tách biệt có chủ đích**: `forecast_next_month.py` chỉ đọc CSV, `predict_future_today.py` chỉ dùng dữ liệu live — tránh lẫn lộn mốc thời gian.
- Mọi phép chuẩn hóa/outlier capping được fit trên tập train rồi áp dụng cho val/test (không rò rỉ dữ liệu).
- Chất lượng dự báo mưa và gió còn thấp (R² < 0.4) do tính ngẫu nhiên cao; phần báo cáo có phân tích chi tiết và hướng cải thiện.
- Báo cáo học thuật: `report_latex/Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.pdf`.
