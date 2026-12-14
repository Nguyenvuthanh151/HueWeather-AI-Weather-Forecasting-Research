# Dự án: Dự báo xu hướng nhiệt độ dài hạn tại Huế bằng LSTM

Mục tiêu: xây dựng pipeline dự báo nhiệt độ trung bình THÁNG cho Thành phố Huế.

Pipeline chính
- CSV gốc (giờ) -> Làm sạch dữ liệu
- Resample → nhiệt độ trung bình THÁNG
- Tạo sequence (12–24 tháng)
- LSTM Regression (predict next month)
- Đánh giá: MAE, RMSE, R²

Chú ý về dữ liệu & API
- Dữ liệu chính: `data/oiko_hue_2015_2025.csv` (2015–2025)
- Chia: 80% (đầu) dùng train, 20% (cuối) dùng test (chronological split)
- Weather API (Open-Meteo) đóng vai trò BỔ TRỢ: cập nhật tháng mới (từ 2025→nay) và benchmark

Tệp chính mới
- `train_monthly.py` — training pipeline (monthly LSTM)
- `forecast_next_month.py` — dự báo tháng tiếp theo dựa trên model đã huấn luyện
- `benchmark_api_vs_lstm.py` — so sánh LSTM vs API (monthly mean)
- `weather_api.py` — đã mở rộng: thêm `fetch_monthly_mean_temperature()`

Chạy nhanh
1. Huấn luyện: `python train_monthly.py`
2. Dự báo tháng tiếp theo: `python forecast_next_month.py`
3. So sánh với API: `python benchmark_api_vs_lstm.py`

Ghi chú kỹ thuật
- Model lưu ở: `model/lstm_monthly_temp.keras`
- Kết quả đánh giá lưu ở: `model/monthly_results.json` và `model/monthly_results.pkl`
- Benchmark lưu: `model/benchmark_results.json` và `model/benchmark_test_table.pkl`

Hạn chế
- Open-Meteo là API thời tiết ngắn hạn; khi dùng cho monthly benchmarking/augmentation, cần kiểm tra coverage (API có thể không có dữ liệu cho một vài tháng).

Nếu muốn, tôi có thể: tối ưu hyperparameters (grid search), thêm đánh giá cross-validation theo time-series, hoặc chỉnh Streamlit `app.py` để chuyển sang giao diện tháng (thay cho giờ).