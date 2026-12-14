# CHANGELOG_FEATUREPIPE.md

## v1.0.0 — Feature Pipeline Integration

### Files mới tạo
- **`feature_pipeline.py`**: Pipeline feature engineering chuẩn dùng chung toàn dự án
  - `build_features(df, mode)` → `(df_features, feature_cols)`
  - Time features: hour, dayofweek, month + sin/cos cyclic encoding
  - Lag features: 7 biến × lags [1,3,7,14,30] (daily) hoặc [1,3,6,12,24] (hourly)
  - Rolling features: mean/std/sum với windows [3,6,12,24]
  - Pressure change: windows [3,6,24]
  - Rain accumulation aggregates: [3,7,14,30]d
  - Wind components: wind_u, wind_v
  - Interaction: heat_index, temp_change_1d/3d
  - Rain flags: rain_flag, heavy_rain_flag
  - Lưu `model/feature_cols_pipeline.pkl`

- **`evaluate_with_baselines.py`**: Đánh giá model vs baselines
  - Persistence baseline (ngày t = ngày t-1)
  - Climatology baseline (trung bình month+day)
  - Walk-forward CV (expanding window, n_splits=5)
  - Báo cáo JSON: `outputs/evaluation_report_*.json`
  - Plots: `outputs/plots/baseline_comparison_*.png`

- **`tests/test_feature_pipeline.py`**: Unit tests
  - Test build_features trả đúng kiểu dữ liệu
  - Test consistency CSV vs API input
  - Test no-lookahead: lag cols NaN ở đầu
  - Test rolling cols có shift(1) trước rolling
  - Test feature_cols_pipeline.pkl được tạo
  - Test rain_flag hợp lệ (0/1)
  - Test cyclic encoding trong [-1,1]

### Files sửa đổi (import + call, không đổi cấu trúc)
- **`data_merge_api.py`**: Import `feature_pipeline.py`, gọi `build_features` sau feature engineering cũ
- **`train_monthly.py`**: Import `feature_pipeline.py`, gọi `build_features` trong `load_model_data`
- **`predict_future_today.py`**: Import và gọi `build_features` trong `fetch_and_combine_live_data`
- **`forecast_next_month.py`**: Import và gọi `build_features` trong `prepare_csv_seed`
- **`app.py`**:
  - Đổi label slider lịch sử: "Days of historical data to fetch for training (180–730)"
  - Thay slider horizon bằng radio options: 7 / 14 / 30 ngày
  - Thêm Diagnostics panel: baseline vs model table, uncertainty coverage, top-10 features

### Backwards compatibility
- Tất cả file cũ, model weights, PKL artifacts KHÔNG bị thay đổi
- feature_pipeline là **optional** — nếu import thất bại thì fallback về logic cũ
- `feature_cols_pipeline.pkl` là file mới, không ghi đè PKL cũ

### Cách chạy kiểm tra
```bash
# 1. Chạy unit tests
python tests/test_feature_pipeline.py

# 2. Đánh giá baselines
python evaluate_with_baselines.py

# 3. Dự báo bình thường (đã tích hợp pipeline)
python predict_future_today.py --quick

# 4. Chạy app
streamlit run app.py
```