"""
Script kiểm tra tất cả artifacts của model.
Verify model CSV (cũ), model Live (đơn biến) và model Multi-Output (mới).
"""

import os
import json
import joblib
import pandas as pd

_BD=os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_BD,'model')
os.chdir(_BD)

print("=" * 70)
print("🔍 KIỂM TRA MODEL ARTIFACTS")
print("=" * 70)

if not os.path.exists(MODEL_DIR):
    print(f"❌ Thư mục {MODEL_DIR} không tồn tại!")
    exit(1)

files = sorted(os.listdir(MODEL_DIR))
print(f"\n📂 Files trong model/ ({len(files)} files):")
for f in files:
    size = os.path.getsize(os.path.join(MODEL_DIR, f))
    print(f"  {f:<50} ({size:>12,} bytes)")


# ════════════════════════════════════════════════════════════════════════════
#  MODEL CSV (đơn biến — train trên oiko_hue_2015_2025.csv)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("📦 MODEL CSV (temperature only — train trên oiko_hue_2015_2025.csv)")
print("=" * 70)

csv_files = {
    'CNN-LSTM model' : 'cnn_lstm_monthly_temp.keras',
    'Scaler X'       : 'scaler_X_monthly.pkl',
    'Scaler Y'       : 'scaler_y_monthly.pkl',
    'Kết quả train'  : 'monthly_results.json',
}
for name, fname in csv_files.items():
    exists = os.path.exists(os.path.join(MODEL_DIR, fname))
    print(f"  {'✅' if exists else '❌'} {name:<22} : {fname}")

results_path = os.path.join(MODEL_DIR, 'monthly_results.json')
if os.path.exists(results_path):
    with open(results_path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    print(f"\n  Dữ liệu train  : {r.get('data_range', 'N/A')}")
    print(f"  Ngày train     : {r.get('training_date', 'N/A')}")
    print(f"  Train/Test     : {int(r.get('train_ratio', 0.9)*100)}% / {int(r.get('test_ratio', 0.1)*100)}%")
    print(f"  Train samples  : {r.get('n_train_samples', 0):,}")
    print(f"  Test samples   : {r.get('n_test_samples', 0):,}")
    print(f"  RMSE (test)    : {r.get('rmse', 0):.4f}°C")
    print(f"  MAE  (test)    : {r.get('mae',  0):.4f}°C")
    print(f"  R²   (test)    : {r.get('r2',   0):.4f}")
else:
    print("\n  ⚪ Chưa có kết quả — chạy: python train_monthly.py")


# ════════════════════════════════════════════════════════════════════════════
#  MODEL LIVE (đơn biến — train trên dữ liệu API thực tế)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("🌐 MODEL LIVE (temperature only — train trên dữ liệu API ~18 tháng)")
print("=" * 70)

live_files = {
    'CNN-LSTM model live' : 'cnn_lstm_live.keras',
    'Scaler X live'       : 'scaler_X_live.pkl',
    'Scaler Y live'       : 'scaler_y_live.pkl',
    'Kết quả train live'  : 'live_results.json',
}
for name, fname in live_files.items():
    exists = os.path.exists(os.path.join(MODEL_DIR, fname))
    print(f"  {'✅' if exists else '⚪'} {name:<24} : {fname}")

live_results_path = os.path.join(MODEL_DIR, 'live_results.json')
if os.path.exists(live_results_path):
    with open(live_results_path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    print(f"\n  Dữ liệu train  : {r.get('data_start','?')} → {r.get('data_end','?')}")
    print(f"  Ngày train     : {r.get('training_date', 'N/A')}")
    print(f"  Dự báo từ      : {r.get('forecast_start', 'N/A')}")
    print(f"  Train days     : {r.get('train_days', 0):,}")
    print(f"  Test days      : {r.get('test_days',  0):,}")
else:
    print("\n  ⚪ Chưa có — chạy tab 'Dự báo Tương lai' trong app hoặc:")
    print("     python forecast_next_month.py --live")


# ════════════════════════════════════════════════════════════════════════════
#  MODEL MULTI-OUTPUT (đa biến — train trên enriched CSV)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("🌈 MODEL MULTI-OUTPUT (temperature + humidity + wind + rain + UV)")
print("=" * 70)

multi_files = {
    'CNN-LSTM multi model'  : 'cnn_lstm_multi.keras',
    'Scaler features'       : 'scaler_feat_multi.pkl',
    'Scaler targets'        : 'scaler_tgt_multi.pkl',
    'Feature columns'       : 'feature_cols_multi.pkl',
    'Target columns'        : 'target_cols_multi.pkl',
    'Kết quả train multi'   : 'multi_results.json',
}
for name, fname in multi_files.items():
    exists = os.path.exists(os.path.join(MODEL_DIR, fname))
    print(f"  {'✅' if exists else '⚪'} {name:<26} : {fname}")

multi_results_path = os.path.join(MODEL_DIR, 'multi_results.json')
if os.path.exists(multi_results_path):
    with open(multi_results_path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    print(f"\n  Dữ liệu train  : {r.get('data_range', 'N/A')}")
    print(f"  Ngày train     : {r.get('training_date', 'N/A')}")
    print(f"  Train/Test     : {int(r.get('train_ratio', 0.9)*100)}% / {int(r.get('test_ratio', 0.1)*100)}%")
    print(f"  Train samples  : {r.get('n_train_samples', 0):,}")
    print(f"  Test samples   : {r.get('n_test_samples',  0):,}")
    print(f"  Input features : {r.get('feature_cols', [])}")
    print(f"  Output targets : {r.get('target_cols',  [])}")
    if 'metrics_per_target' in r:
        print(f"\n  📊 Metrics per target (test set):")
        for col, m in r['metrics_per_target'].items():
            print(f"     {col:<28}: RMSE={m['rmse']:.3f} | MAE={m['mae']:.3f} | R²={m['r2']:.3f}")
else:
    print("\n  ⚪ Chưa có — chạy:")
    print("     python data_merge_api.py")
    print("     python train_monthly.py --enriched")


# ════════════════════════════════════════════════════════════════════════════
#  MODEL LIVE MULTI-OUTPUT (đa biến — train trên live_training_data.csv)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("🌐🌈 MODEL LIVE MULTI-OUTPUT (đa biến — train trên dữ liệu API mới nhất)")
print("=" * 70)

live_multi_files = {
    'CNN-LSTM live multi model' : 'cnn_lstm_live_multi.keras',
    'Scaler features live'      : 'scaler_feat_live_multi.pkl',
    'Scaler targets live'       : 'scaler_tgt_live_multi.pkl',
    'Feature columns live'      : 'feat_cols_live_multi.pkl',
    'Target columns live'       : 'tgt_cols_live_multi.pkl',
    'Kết quả train live multi'  : 'live_multi_results.json',
}
for name, fname in live_multi_files.items():
    exists = os.path.exists(os.path.join(MODEL_DIR, fname))
    print(f"  {'✅' if exists else '⚪'} {name:<30} : {fname}")

live_multi_path = os.path.join(MODEL_DIR, 'live_multi_results.json')
if os.path.exists(live_multi_path):
    with open(live_multi_path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    print(f"\n  Ngày train     : {r.get('training_date', 'N/A')}")
    print(f"  Train days     : {r.get('train_days', 0):,}")
    print(f"  Test days      : {r.get('test_days',  0):,}")
    print(f"  Input features : {r.get('feature_cols', [])}")
    print(f"  Output targets : {r.get('target_cols',  [])}")
else:
    print("\n  ⚪ Chưa có — chạy:")
    print("     python predict_future_today.py")


# ════════════════════════════════════════════════════════════════════════════
#  DỮ LIỆU CSV
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("📄 DỮ LIỆU CSV")
print("=" * 70)

csv_data_files = [
    ("CSV gốc (oiko 2015-2025)",    "data/oiko_hue_2015_2025.csv",          "❌ THIẾU"),
    ("CSV enriched (đa biến)",      "data/oiko_hue_2015_2025_enriched.csv", "⚪ Chưa có"),
    ("CSV live (API đơn biến)",     "data/hue_weather_live.csv",            "⚪ Chưa có"),
    ("CSV live training (đa biến)", "data/live_training_data.csv",          "⚪ Chưa có"),
]

for label, path, missing_icon in csv_data_files:
    if os.path.exists(path):
        total = sum(1 for _ in open(path, encoding='utf-8', errors='ignore')) - 1
        size  = os.path.getsize(path)
        # Đọc cột
        try:
            df_head = pd.read_csv(path, nrows=0)
            cols    = list(df_head.columns)
            col_str = f"{len(cols)} cột"
        except Exception:
            col_str = "?"
        print(f"  ✅ {label:<32}: {total:>8,} dòng | {col_str} | {size/1024/1024:.1f} MB")
        print(f"     📁 {path}")
    else:
        print(f"  {missing_icon} {label:<32}: {path}")

# Hiển thị cột enriched nếu có
enriched_path = os.path.join(_BD, "data", "oiko_hue_2015_2025_enriched.csv")
if os.path.exists(enriched_path):
    try:
        df_cols = pd.read_csv(enriched_path, nrows=0)
        print(f"\n  📋 Cột enriched CSV: {list(df_cols.columns)}")
    except Exception:
        pass


# ════════════════════════════════════════════════════════════════════════════
#  TÓM TẮT TRẠNG THÁI
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("📋 TÓM TẮT TRẠNG THÁI")
print("=" * 70)

has_csv_model        = os.path.exists(os.path.join(MODEL_DIR, 'cnn_lstm_monthly_temp.keras'))
has_csv_scalers      = (os.path.exists(os.path.join(MODEL_DIR, 'scaler_X_monthly.pkl')) and
                        os.path.exists(os.path.join(MODEL_DIR, 'scaler_y_monthly.pkl')))
has_live_model       = os.path.exists(os.path.join(MODEL_DIR, 'cnn_lstm_live.keras'))
has_multi_model      = os.path.exists(os.path.join(MODEL_DIR, 'cnn_lstm_multi.keras'))
has_live_multi_model = os.path.exists(os.path.join(MODEL_DIR, 'cnn_lstm_live_multi.keras'))
has_enriched_csv     = os.path.exists(os.path.join(_BD, "data", "oiko_hue_2015_2025_enriched.csv"))

statuses = [
    ("Tab Dự báo từ CSV",
     has_csv_model and has_csv_scalers,
     "python train_monthly.py"),

    ("Tab Dự báo Tương lai",
     has_live_model,
     "python forecast_next_month.py --live  (hoặc bấm nút trong app)"),

    ("Tab Dự báo Đa biến (enriched)",
     has_multi_model,
     "python data_merge_api.py  →  python train_monthly.py --enriched"),

    ("predict_future_today.py",
     has_live_multi_model,
     "python predict_future_today.py"),
]

print()
for label, ready, fix_cmd in statuses:
    icon = "✅ Sẵn sàng" if ready else "⚪ Chưa có"
    print(f"  {icon:<15} — {label}")
    if not ready:
        print(f"               Chạy: {fix_cmd}")

print()
print("  👉 Chạy app : streamlit run app.py")
print("  👉 Kiểm tra : python check_model_artifacts.py")
print("=" * 70)