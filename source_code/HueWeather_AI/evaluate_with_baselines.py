"""
evaluate_with_baselines.py — Đánh giá đầy đủ model vs baselines

Evaluation suite chuẩn:
  ✅ Regression metrics: RMSE, MAE, Bias (ME), MAPE, R²
  ✅ Classification metrics: Accuracy, Precision, Recall, F1, Confusion Matrix
  ✅ Baseline: Persistence + Climatology
  ✅ Time-series split (NO random split — chronological only)
  ✅ Walk-forward / expanding-window CV
  ✅ ROC curve + AUC (cho rain classification)
  ✅ Actual vs Predicted plots (tất cả biến output)

Output:
  - outputs/evaluation_report_*.json
  - outputs/plots/actual_vs_predicted_*.png
  - outputs/plots/baseline_comparison_*.png
  - outputs/plots/cv_results_*.png
  - outputs/plots/roc_curve_*.png
  - outputs/plots/confusion_matrix_*.png

Usage:
    python evaluate_with_baselines.py
    python evaluate_with_baselines.py --target temperature
    python evaluate_with_baselines.py --n-splits 5
    python evaluate_with_baselines.py --all-targets   # đánh giá tất cả 6 biến
    python evaluate_with_baselines.py --no-plot
"""

import os
import sys
import json
import joblib
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings('ignore')

_BD       = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(_BD, 'data', 'oiko_hue_2015_2025.csv')
MODEL_DIR = os.path.join(_BD, 'model')
OUT_DIR   = os.path.join(_BD, 'outputs')
PLOTS_DIR = os.path.join(_BD, 'outputs', 'plots')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Ngưỡng mưa cho classification
RAIN_THRESHOLD = 0.1      # mm — rain/no-rain
HEAVY_THRESHOLD = 50.0    # mm — heavy rain


# ═══════════════════════════════════════════════════════════════
#  REGRESSION METRICS
# ═══════════════════════════════════════════════════════════════

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                label: str = '') -> dict:
    """
    RMSE, MAE, Bias (Mean Error), MAPE, R²
    Bias > 0 → model over-predict; Bias < 0 → under-predict
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return {}
    yt, yp = y_true[mask], y_pred[mask]

    mae  = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    bias = float(np.mean(yp - yt))          # Mean Error (signed)
    try:   r2 = float(r2_score(yt, yp))
    except: r2 = 0.0

    mape_mask = np.abs(yt) > 0.01
    mape = float(np.mean(np.abs((yt[mape_mask] - yp[mape_mask]) / yt[mape_mask])) * 100) \
           if mape_mask.sum() > 0 else float('nan')

    result = {
        'RMSE': round(rmse, 4),
        'MAE' : round(mae,  4),
        'Bias': round(bias, 4),
        'R2'  : round(r2,   4),
        'MAPE': round(mape, 2) if not np.isnan(mape) else None,
        'n'   : int(mask.sum()),
    }
    if label:
        mape_s = f"{mape:.2f}%" if not np.isnan(mape) else "N/A"
        bias_dir = "↑ over" if bias > 0 else "↓ under"
        print(f"  [{label}] RMSE={rmse:.4f} | MAE={mae:.4f} | "
              f"Bias={bias:+.4f}({bias_dir}) | R²={r2:.4f} | MAPE={mape_s}")
    return result


# Alias để tương thích với code cũ
def compute_metrics(y_true, y_pred, label=''):
    return compute_regression_metrics(np.asarray(y_true), np.asarray(y_pred), label)


# ═══════════════════════════════════════════════════════════════
#  CLASSIFICATION METRICS
# ═══════════════════════════════════════════════════════════════

def compute_classification_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray,
                                    threshold: float = 0.5,
                                    label: str = '') -> dict:
    """
    Binary classification metrics:
    Accuracy, Precision, Recall, F1, Confusion Matrix
    y_pred_prob: continuous values (lượng mưa) — binarize theo threshold
    """
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, confusion_matrix)

    mask = np.isfinite(y_true) & np.isfinite(y_pred_prob)
    if mask.sum() < 4:
        return {}
    yt, yp_prob = y_true[mask], y_pred_prob[mask]

    # Binarize
    yt_bin  = (yt       >= threshold).astype(int)
    yp_bin  = (yp_prob  >= threshold).astype(int)

    # Kiểm tra có cả 2 class không
    if len(np.unique(yt_bin)) < 2:
        return {'note': 'chỉ có 1 class trong y_true, không tính được classification metrics'}

    acc  = float(accuracy_score(yt_bin, yp_bin))
    prec = float(precision_score(yt_bin, yp_bin, zero_division=0))
    rec  = float(recall_score(yt_bin, yp_bin, zero_division=0))
    f1   = float(f1_score(yt_bin, yp_bin, zero_division=0))
    cm   = confusion_matrix(yt_bin, yp_bin).tolist()

    tn, fp, fn, tp = confusion_matrix(yt_bin, yp_bin).ravel() \
        if confusion_matrix(yt_bin, yp_bin).size == 4 else (0, 0, 0, 0)

    result = {
        'threshold'     : threshold,
        'accuracy'      : round(acc,  4),
        'precision'     : round(prec, 4),
        'recall'        : round(rec,  4),
        'f1'            : round(f1,   4),
        'confusion_matrix': cm,
        'TP': int(tp), 'TN': int(tn),
        'FP': int(fp), 'FN': int(fn),
        'n_positive'    : int(yt_bin.sum()),
        'n_negative'    : int((1 - yt_bin).sum()),
        'n'             : int(mask.sum()),
    }
    if label:
        print(f"  [{label}] Acc={acc:.4f} | Prec={prec:.4f} | "
              f"Recall={rec:.4f} | F1={f1:.4f} | TP={tp} TN={tn} FP={fp} FN={fn}")
    return result


# ═══════════════════════════════════════════════════════════════
#  ROC + AUC
# ═══════════════════════════════════════════════════════════════

def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray,
                    threshold: float = 0.1) -> dict:
    """
    ROC curve + AUC.
    y_score: giá trị liên tục (vd: lượng mưa dự báo)
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    mask = np.isfinite(y_true) & np.isfinite(y_score)
    if mask.sum() < 4:
        return {}
    yt, ys = y_true[mask], y_score[mask]
    yt_bin = (yt >= threshold).astype(int)

    if len(np.unique(yt_bin)) < 2:
        return {'note': 'chỉ có 1 class, không tính được ROC/AUC'}

    # Normalize score về [0,1] nếu cần
    ys_norm = ys.copy()
    if ys_norm.max() > 1.0:
        ys_max = ys_norm.max()
        if ys_max > 0:
            ys_norm = ys_norm / ys_max

    try:
        auc = float(roc_auc_score(yt_bin, ys_norm))
        fpr, tpr, thresholds = roc_curve(yt_bin, ys_norm)
        return {
            'auc'       : round(auc, 4),
            'fpr'       : fpr.tolist(),
            'tpr'       : tpr.tolist(),
            'thresholds': thresholds.tolist(),
        }
    except Exception as e:
        return {'error': str(e)}


# ═══════════════════════════════════════════════════════════════
#  BASELINES
# ═══════════════════════════════════════════════════════════════

def persistence_baseline(series: pd.Series) -> pd.Series:
    """Persistence: y_hat(t) = y(t-1)"""
    return series.shift(1)


def climatology_baseline(series: pd.Series, dates: pd.Series,
                          train_mask: np.ndarray = None) -> pd.Series:
    """
    Climatology: mean theo (month, day).
    Nếu train_mask được cung cấp, chỉ fit trên train set (no leakage).
    """
    df_tmp = pd.DataFrame({
        'val': series.values,
        'dt' : pd.to_datetime(dates.values),
    })
    df_tmp['md'] = df_tmp['dt'].dt.strftime('%m-%d')

    if train_mask is not None:
        clim_map = df_tmp[train_mask].groupby('md')['val'].mean().to_dict()
    else:
        clim_map = df_tmp.groupby('md')['val'].mean().to_dict()

    result = df_tmp['md'].map(clim_map).fillna(series.mean())
    return pd.Series(result.values, index=series.index)


# ═══════════════════════════════════════════════════════════════
#  TIME-SERIES SPLIT (KHÔNG RANDOM)
# ═══════════════════════════════════════════════════════════════

def walk_forward_cv(df: pd.DataFrame, target: str = 'temperature',
                    n_splits: int = 5, test_size: int = 60) -> list:
    """
    Walk-forward expanding-window CV.
    - Chronological only (NO random split)
    - Mỗi fold: train [0..train_end], test [train_end..train_end+test_size]
    - Đánh giá cả regression + classification metrics
    """
    df = df.dropna(subset=[target]).reset_index(drop=True)
    n  = len(df)
    min_train = max(n_splits * test_size, 365)

    if n < min_train + test_size:
        n_splits = max(1, (n - test_size) // test_size)
        print(f"  WARN: Giảm xuống {n_splits} folds do dữ liệu ít ({n} rows)")

    fold_results = []
    step = max(1, (n - min_train - test_size) // max(n_splits - 1, 1))

    for fold in range(n_splits):
        train_end = min_train + fold * step
        if train_end + test_size > n:
            break

        df_train = df.iloc[:train_end].copy()
        df_test  = df.iloc[train_end:train_end + test_size].copy()

        y_true = df_test[target].values

        # Persistence: y(t-1) cho toàn bộ test
        persist_idx  = train_end - 1
        persist_pred = df.iloc[persist_idx:persist_idx + test_size][target].values
        if len(persist_pred) < len(y_true):
            persist_pred = np.pad(persist_pred, (0, len(y_true) - len(persist_pred)),
                                   constant_values=float(df_train[target].mean()))

        # Climatology (fit trên train only)
        train_mask = np.zeros(n, dtype=bool)
        train_mask[:train_end] = True
        clim_series = climatology_baseline(df[target], df['datetime'], train_mask)
        clim_pred   = clim_series.iloc[train_end:train_end + test_size].values

        n_min = min(len(y_true), len(persist_pred), len(clim_pred))

        fold_result = {
            'fold'       : fold + 1,
            'train_size' : len(df_train),
            'test_size'  : len(df_test),
            'train_end'  : str(df_train['datetime'].iloc[-1])[:10] if 'datetime' in df_train else '',
            'test_start' : str(df_test['datetime'].iloc[0])[:10]   if 'datetime' in df_test  else '',
            'test_end'   : str(df_test['datetime'].iloc[-1])[:10]  if 'datetime' in df_test  else '',
            'persistence': {
                'regression'     : compute_regression_metrics(y_true[:n_min], persist_pred[:n_min]),
                'classification' : compute_classification_metrics(
                    y_true[:n_min], persist_pred[:n_min], threshold=RAIN_THRESHOLD
                ) if target == 'precipitation' else {},
            },
            'climatology': {
                'regression'     : compute_regression_metrics(y_true[:n_min], clim_pred[:n_min]),
                'classification' : compute_classification_metrics(
                    y_true[:n_min], clim_pred[:n_min], threshold=RAIN_THRESHOLD
                ) if target == 'precipitation' else {},
            },
        }
        fold_results.append(fold_result)

        p_rmse = fold_result['persistence']['regression'].get('RMSE', 0)
        c_rmse = fold_result['climatology']['regression'].get('RMSE', 0)
        p_bias = fold_result['persistence']['regression'].get('Bias', 0)
        print(f"  Fold {fold+1}: train={len(df_train)} [{fold_result['train_end']}] "
              f"test={len(df_test)} [{fold_result['test_start']}→{fold_result['test_end']}] | "
              f"Persist RMSE={p_rmse:.4f} Bias={p_bias:+.4f} | Clim RMSE={c_rmse:.4f}")

    return fold_results


# ═══════════════════════════════════════════════════════════════
#  LOAD DATA & MODEL PREDICTIONS
# ═══════════════════════════════════════════════════════════════

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    if 'datetime (UTC)' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime (UTC)'], errors='coerce')
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
    return df


def load_model_predictions() -> dict:
    pred_path = os.path.join(MODEL_DIR, 'test_predictions.pkl')
    if not os.path.exists(pred_path):
        return {}
    try:
        return joblib.load(pred_path)
    except Exception as e:
        print(f"  WARN: Không load được test_predictions.pkl: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════
#  PLOTS
# ═══════════════════════════════════════════════════════════════

def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                              dates: np.ndarray, target: str,
                              persist_pred: np.ndarray = None,
                              clim_pred: np.ndarray = None,
                              metrics: dict = None):
    """Actual vs Predicted plot với baselines."""
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("matplotlib chưa cài"); return

    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    dt = pd.to_datetime(dates)

    # ── Panel 1: Time series ──────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(dt, y_true, color='#2980b9', lw=1.8, label='Thực tế', zorder=4)
    ax.plot(dt, y_pred, color='#e74c3c', lw=1.5, ls='-',
            label='CNN-LSTM Dự báo', zorder=3, alpha=0.9)
    if persist_pred is not None:
        n_p = min(len(dt), len(persist_pred))
        ax.plot(dt[:n_p], persist_pred[:n_p], color='#e67e22', lw=1.2,
                ls='--', label='Persistence', alpha=0.7)
    if clim_pred is not None:
        n_c = min(len(dt), len(clim_pred))
        ax.plot(dt[:n_c], clim_pred[:n_c], color='#27ae60', lw=1.2,
                ls=':', label='Climatology', alpha=0.7)

    ax.set_title(f'Actual vs Predicted — {target} (Test Set 15%)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')

    # Thêm metrics text
    if metrics:
        rmse = metrics.get('RMSE', 0)
        mae  = metrics.get('MAE', 0)
        bias = metrics.get('Bias', 0)
        r2   = metrics.get('R2', 0)
        ax.text(0.01, 0.97,
                f"RMSE={rmse:.3f}  MAE={mae:.3f}  Bias={bias:+.3f}  R²={r2:.3f}",
                transform=ax.transAxes, fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # ── Panel 2: Scatter (actual vs predicted) ────────────────────────────────
    ax2 = axes[1]
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    ax2.scatter(y_true[mask], y_pred[mask], alpha=0.4, s=15,
                color='#e74c3c', label='CNN-LSTM')

    # Perfect prediction line
    mn = min(y_true[mask].min(), y_pred[mask].min())
    mx = max(y_true[mask].max(), y_pred[mask].max())
    ax2.plot([mn, mx], [mn, mx], 'k--', lw=1.5, alpha=0.6, label='Perfect (y=x)')

    ax2.set_xlabel(f'Thực tế ({target})', fontsize=10)
    ax2.set_ylabel(f'Dự báo ({target})', fontsize=10)
    ax2.set_title(f'Scatter: Thực tế vs Dự báo — {target}', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(PLOTS_DIR, f'actual_vs_predicted_{target}_{ts}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Actual vs Predicted: {path}")
    return path


def plot_confusion_matrix(cm: list, target: str, threshold: float):
    """Vẽ confusion matrix."""
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        # fallback không dùng seaborn
        try:
            import matplotlib; matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            _no_sns = True
        except ImportError:
            print("matplotlib chưa cài"); return
        _no_sns = False

    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        import seaborn as sns
        sns.heatmap(cm_arr, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    except ImportError:
        im = ax.imshow(cm_arr, cmap='Blues')
        plt.colorbar(im, ax=ax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_arr[i, j]), ha='center', va='center',
                        fontsize=14, fontweight='bold')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['No', 'Yes'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['No', 'Yes'])

    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title(f'Confusion Matrix — {target} ≥ {threshold} mm', fontsize=11, fontweight='bold')
    plt.tight_layout()

    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(PLOTS_DIR, f'confusion_matrix_{target}_{ts}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Confusion Matrix: {path}")
    return path


def plot_roc_curve(roc_data: dict, target: str, threshold: float):
    """Vẽ ROC curve với AUC."""
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib chưa cài"); return

    if 'error' in roc_data or 'note' in roc_data:
        print(f"  ⚠️  ROC: {roc_data.get('error', roc_data.get('note',''))}")
        return

    fpr = roc_data.get('fpr', [])
    tpr = roc_data.get('tpr', [])
    auc = roc_data.get('auc', 0)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='#e74c3c', lw=2.5,
            label=f'CNN-LSTM (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6, label='Random classifier')
    ax.fill_between(fpr, tpr, alpha=0.08, color='#e74c3c')

    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(f'ROC Curve — {target} (threshold={threshold} mm)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(PLOTS_DIR, f'roc_curve_{target}_{ts}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 ROC Curve (AUC={auc:.4f}): {path}")
    return path


def plot_baseline_comparison(df: pd.DataFrame, target: str,
                              model_preds: dict = None):
    """Baseline comparison time series."""
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("matplotlib chưa cài"); return

    n = len(df)
    n_test = max(int(n * 0.15), 30)
    df_test  = df.iloc[-n_test:].copy().reset_index(drop=True)
    df_train = df.iloc[:-n_test].copy()

    persist_pred = df.iloc[-(n_test+1):-1][target].values
    train_mask   = np.zeros(n, dtype=bool)
    train_mask[:n - n_test] = True
    clim_series  = climatology_baseline(df[target], df['datetime'], train_mask)
    clim_pred    = clim_series.iloc[-n_test:].values
    y_true       = df_test[target].values

    dates = pd.to_datetime(df_test['datetime'])
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, y_true,       color='#2980b9', lw=2,   label='Thực tế', zorder=4)
    n_p = min(len(dates), len(persist_pred))
    n_c = min(len(dates), len(clim_pred))
    ax.plot(dates[:n_p], persist_pred[:n_p], color='#e67e22', lw=1.5,
            ls='--', label='Persistence', alpha=0.8)
    ax.plot(dates[:n_c], clim_pred[:n_c],    color='#27ae60', lw=1.5,
            ls=':',  label='Climatology', alpha=0.8)

    if model_preds and 'y_pred' in model_preds and 'target_cols' in model_preds:
        tgt_cols = model_preds['target_cols']
        if target in tgt_cols:
            idx = tgt_cols.index(target)
            yp  = model_preds['y_pred']
            if yp is not None and len(yp) > 0:
                yp_col  = yp[:, idx] if yp.ndim > 1 else yp
                n_model = min(len(yp_col), n_test)
                ax.plot(dates[-n_model:], yp_col[-n_model:],
                        color='#e74c3c', lw=2, ls='-',
                        label='CNN-LSTM Model', alpha=0.9, zorder=5)

    ax.set_title(f'Baseline Comparison — {target} (Test 15%)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    plt.tight_layout()

    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(PLOTS_DIR, f'baseline_comparison_{target}_{ts}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Baseline Comparison: {path}")
    return path


def plot_cv_results(fold_results: list, target: str):
    """RMSE theo fold (Persistence vs Climatology)."""
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    folds        = [r['fold'] for r in fold_results]
    persist_rmse = [r['persistence']['regression'].get('RMSE', 0) for r in fold_results]
    clim_rmse    = [r['climatology']['regression'].get('RMSE', 0) for r in fold_results]
    persist_bias = [r['persistence']['regression'].get('Bias', 0) for r in fold_results]
    clim_bias    = [r['climatology']['regression'].get('Bias', 0) for r in fold_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(folds))
    w = 0.35

    ax1.bar(x - w/2, persist_rmse, w, label='Persistence', color='#e67e22', alpha=0.8)
    ax1.bar(x + w/2, clim_rmse,    w, label='Climatology', color='#27ae60', alpha=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels([f'F{f}' for f in folds])
    ax1.set_ylabel('RMSE'); ax1.set_title(f'CV RMSE — {target}', fontweight='bold')
    ax1.legend(); ax1.grid(axis='y', alpha=0.3)

    ax2.bar(x - w/2, persist_bias, w, label='Persistence', color='#e67e22', alpha=0.8)
    ax2.bar(x + w/2, clim_bias,    w, label='Climatology', color='#27ae60', alpha=0.8)
    ax2.axhline(0, color='black', lw=1, ls='--')
    ax2.set_xticks(x); ax2.set_xticklabels([f'F{f}' for f in folds])
    ax2.set_ylabel('Bias (ME)'); ax2.set_title(f'CV Bias — {target}', fontweight='bold')
    ax2.legend(); ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(PLOTS_DIR, f'cv_results_{target}_{ts}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 CV Results: {path}")


# ═══════════════════════════════════════════════════════════════
#  EVALUATE ONE TARGET
# ═══════════════════════════════════════════════════════════════

def evaluate_target(df: pd.DataFrame, target: str,
                    model_preds: dict,
                    n_splits: int = 5, test_size: int = 60,
                    do_plot: bool = True) -> dict:
    """
    Đánh giá đầy đủ cho 1 biến target:
    - Regression metrics (RMSE, MAE, Bias, MAPE, R²)
    - Classification metrics (accuracy, precision, recall, F1, CM)
    - ROC + AUC
    - Baseline comparison
    - Walk-forward CV
    """
    print(f"\n{'='*70}")
    print(f"  TARGET: {target}")
    print(f"{'='*70}")

    n = len(df)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)
    n_test  = n - n_train - n_val

    df_train = df.iloc[:n_train]
    df_val   = df.iloc[n_train:n_train + n_val]
    df_test  = df.iloc[n_train + n_val:]

    y_true_test = df_test[target].values

    report_target = {
        'target'        : target,
        'split'         : {'train': len(df_train), 'val': len(df_val), 'test': len(df_test)},
        'regression'    : {},
        'classification': {},
        'roc_auc'       : {},
        'baselines'     : {},
        'walk_forward_cv': {},
        'model_vs_baseline': {},
    }

    # ── 1. Baseline Regression metrics ────────────────────────────────────────
    print(f"\n[1] Baseline regression metrics (Test {n_test} ngày):")

    # Persistence
    persist_idx  = n_train + n_val - 1
    persist_pred = df.iloc[persist_idx:persist_idx + n_test][target].values
    if len(persist_pred) < n_test:
        persist_pred = np.pad(persist_pred, (0, n_test - len(persist_pred)),
                               constant_values=float(df_train[target].mean()))

    persist_reg = compute_regression_metrics(y_true_test[:len(persist_pred)],
                                              persist_pred, label='Persistence')

    # Climatology (fit trên train only — no leakage)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[:n_train] = True
    clim_series  = climatology_baseline(df[target], df['datetime'], train_mask)
    clim_pred    = clim_series.iloc[n_train + n_val:].values[:n_test]

    clim_reg = compute_regression_metrics(y_true_test[:len(clim_pred)],
                                           clim_pred, label='Climatology')

    report_target['baselines']['persistence'] = {'regression': persist_reg}
    report_target['baselines']['climatology']  = {'regression': clim_reg}

    # ── 2. Classification metrics cho target (nếu là precipitation) ───────────
    is_rain_target = target == 'precipitation'
    thresh = RAIN_THRESHOLD if is_rain_target else None

    if is_rain_target:
        print(f"\n[2] Baseline classification metrics (threshold={RAIN_THRESHOLD}mm):")
        persist_cls = compute_classification_metrics(
            y_true_test[:len(persist_pred)], persist_pred,
            threshold=RAIN_THRESHOLD, label='Persistence (rain)')
        clim_cls = compute_classification_metrics(
            y_true_test[:len(clim_pred)], clim_pred,
            threshold=RAIN_THRESHOLD, label='Climatology (rain)')

        report_target['baselines']['persistence']['classification'] = persist_cls
        report_target['baselines']['climatology']['classification']  = clim_cls

    # ── 3. Model metrics ───────────────────────────────────────────────────────
    print(f"\n[3] Model (CNN-LSTM) metrics:")
    if model_preds and 'y_pred' in model_preds and 'target_cols' in model_preds:
        tgt_cols = model_preds['target_cols']
        if target in tgt_cols:
            idx = tgt_cols.index(target)
            yp  = model_preds['y_pred']
            yt  = model_preds['y_true']
            if yp is not None and len(yp) > 0:
                yp_col = yp[:, idx] if yp.ndim > 1 else yp
                yt_col = yt[:, idx] if yt.ndim > 1 else yt
                n_min  = min(len(yp_col), len(yt_col))

                model_reg = compute_regression_metrics(
                    yt_col[:n_min], yp_col[:n_min], label='CNN-LSTM')
                report_target['regression'] = model_reg

                # Model uplift vs baselines
                if persist_reg and model_reg:
                    uplift_persist = persist_reg.get('RMSE', 0) - model_reg.get('RMSE', 0)
                    uplift_clim    = clim_reg.get('RMSE', 0)    - model_reg.get('RMSE', 0)
                    print(f"  Uplift vs Persistence RMSE: {uplift_persist:+.4f}")
                    print(f"  Uplift vs Climatology RMSE : {uplift_clim:+.4f}")
                    report_target['model_vs_baseline'] = {
                        'uplift_vs_persistence_rmse': round(uplift_persist, 4),
                        'uplift_vs_climatology_rmse' : round(uplift_clim, 4),
                    }

                # Classification metrics cho model
                if is_rain_target:
                    print(f"\n  Classification metrics model (threshold={RAIN_THRESHOLD}mm):")
                    model_cls = compute_classification_metrics(
                        yt_col[:n_min], yp_col[:n_min],
                        threshold=RAIN_THRESHOLD, label='CNN-LSTM (rain)')
                    report_target['classification'] = model_cls

                    # ROC + AUC
                    print(f"\n  ROC + AUC:")
                    roc_data = compute_roc_auc(yt_col[:n_min], yp_col[:n_min],
                                               threshold=RAIN_THRESHOLD)
                    auc_val  = roc_data.get('auc', 0)
                    if auc_val:
                        print(f"  AUC = {auc_val:.4f}")
                    # Lưu roc (bỏ arrays lớn, chỉ lưu auc và sample)
                    report_target['roc_auc'] = {
                        'auc': roc_data.get('auc'),
                        'note': 'full fpr/tpr arrays in plot only',
                    }

                    if do_plot:
                        # Confusion matrix
                        if model_cls.get('confusion_matrix'):
                            plot_confusion_matrix(model_cls['confusion_matrix'],
                                                  target, RAIN_THRESHOLD)
                        # ROC plot
                        if not roc_data.get('error') and not roc_data.get('note'):
                            plot_roc_curve(roc_data, target, RAIN_THRESHOLD)

                # Actual vs Predicted plot
                if do_plot:
                    n_plot = min(n_min, n_test)
                    test_dates = (model_preds.get('test_dates') or
                                  df_test['datetime'].values if 'datetime' in df_test.columns else None)
                    if test_dates is not None:
                        test_dates = test_dates[:n_plot]
                    plot_actual_vs_predicted(
                        y_true=yt_col[:n_plot],
                        y_pred=yp_col[:n_plot],
                        dates=test_dates if test_dates is not None else np.arange(n_plot),
                        target=target,
                        persist_pred=persist_pred[:n_plot],
                        clim_pred=clim_pred[:n_plot],
                        metrics=model_reg,
                    )
        else:
            print(f"  '{target}' không có trong target_cols của model.")
    else:
        print("  Không tìm thấy test_predictions.pkl → chỉ đánh giá baselines.")

    # ── 4. Walk-Forward CV ─────────────────────────────────────────────────────
    print(f"\n[4] Walk-Forward CV ({n_splits} folds × {test_size} ngày):")
    fold_results = walk_forward_cv(df, target=target,
                                    n_splits=n_splits, test_size=test_size)
    report_target['walk_forward_cv']['folds'] = fold_results

    if fold_results:
        p_rmse_avg   = np.mean([f['persistence']['regression'].get('RMSE', 0) for f in fold_results])
        c_rmse_avg   = np.mean([f['climatology']['regression'].get('RMSE', 0) for f in fold_results])
        p_bias_avg   = np.mean([f['persistence']['regression'].get('Bias', 0) for f in fold_results])
        report_target['walk_forward_cv']['avg_persistence_rmse'] = round(float(p_rmse_avg), 4)
        report_target['walk_forward_cv']['avg_climatology_rmse']  = round(float(c_rmse_avg), 4)
        report_target['walk_forward_cv']['avg_persistence_bias']  = round(float(p_bias_avg), 4)
        print(f"  CV avg — Persist RMSE={p_rmse_avg:.4f} Bias={p_bias_avg:+.4f} | "
              f"Clim RMSE={c_rmse_avg:.4f}")
        if do_plot:
            plot_cv_results(fold_results, target)

    # ── 5. Baseline comparison plot ────────────────────────────────────────────
    if do_plot:
        plot_baseline_comparison(df, target, model_preds)

    return report_target


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Đánh giá đầy đủ: regression + classification + baseline + CV + ROC'
    )
    parser.add_argument('--target',      default='temperature',
                        help='Biến mục tiêu chính (mặc định: temperature)')
    parser.add_argument('--all-targets', action='store_true',
                        help='Đánh giá tất cả 6 biến output')
    parser.add_argument('--n-splits',    type=int, default=5)
    parser.add_argument('--test-size',   type=int, default=60)
    parser.add_argument('--no-plot',     action='store_true')
    args = parser.parse_args()

    print('=' * 70)
    print('EVALUATE WITH BASELINES — Full Evaluation Suite')
    print(f'  Regression : RMSE, MAE, Bias, MAPE, R²')
    print(f'  Classification: Accuracy, Precision, Recall, F1, Confusion Matrix')
    print(f'  Baseline   : Persistence + Climatology (no data leakage)')
    print(f'  CV         : Walk-forward time-series split (NO random)')
    print(f'  ROC + AUC  : cho precipitation (rain/no-rain)')
    print(f'  Plots      : Actual vs Predicted, ROC, CM, Baseline Comparison')
    print('=' * 70)

    if not os.path.exists(CSV_PATH):
        print(f"Không tìm thấy: {CSV_PATH}"); sys.exit(1)

    df = load_data(CSV_PATH)
    print(f"\nData: {len(df):,} ngày | {df['datetime'].min().date()} → {df['datetime'].max().date()}")

    model_preds = load_model_predictions()
    if model_preds:
        tgt_cols = model_preds.get('target_cols', [])
        print(f"Model predictions loaded: {tgt_cols}")
    else:
        print("  ⚠️  Không tìm thấy test_predictions.pkl — chỉ đánh giá baselines")
        print("     Chạy 'python train_monthly.py' để tạo file này")

    # Xác định targets cần đánh giá
    ALL_TARGETS = ['temperature', 'precipitation', 'precipitation_probability',
                   'wind_speed', 'wind_direction', 'wind_gust', 'uv_index']
    if args.all_targets:
        targets = [t for t in ALL_TARGETS if t in df.columns]
        print(f"\nĐánh giá tất cả {len(targets)} biến: {targets}")
    else:
        if args.target not in df.columns:
            print(f"Không tìm thấy cột '{args.target}' trong CSV."); sys.exit(1)
        targets = [args.target]

    # Chạy evaluation
    full_report = {
        'generated_at' : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'data_range'   : f"{df['datetime'].min().date()} → {df['datetime'].max().date()}",
        'data_rows'    : len(df),
        'n_splits'     : args.n_splits,
        'test_size'    : args.test_size,
        'rain_threshold': RAIN_THRESHOLD,
        'split_method' : 'chronological_70_15_15 (no random)',
        'targets'      : {},
    }

    for target in targets:
        result = evaluate_target(
            df=df, target=target,
            model_preds=model_preds,
            n_splits=args.n_splits,
            test_size=args.test_size,
            do_plot=not args.no_plot,
        )
        full_report['targets'][target] = result

    # Lưu báo cáo JSON
    ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_json = os.path.join(OUT_DIR, f'evaluation_report_{ts}.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n💾 Báo cáo JSON: {out_json}")

    # In tóm tắt
    print('\n' + '=' * 70)
    print('✅ HOÀN TẤT ĐÁNH GIÁ')
    print(f"{'Target':<18} {'Model RMSE':>12} {'Persist RMSE':>14} {'Clim RMSE':>11} "
          f"{'Bias':>8} {'R²':>8}")
    print('-' * 80)
    for target, res in full_report['targets'].items():
        m_rmse = res.get('regression', {}).get('RMSE', '-')
        p_rmse = res.get('baselines', {}).get('persistence', {}).get('regression', {}).get('RMSE', '-')
        c_rmse = res.get('baselines', {}).get('climatology', {}).get('regression', {}).get('RMSE', '-')
        bias   = res.get('regression', {}).get('Bias', '-')
        r2     = res.get('regression', {}).get('R2', '-')

        def _fmt(v): return f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"{target:<18} {_fmt(m_rmse):>12} {_fmt(p_rmse):>14} "
              f"{_fmt(c_rmse):>11} {_fmt(bias):>8} {_fmt(r2):>8}")

        # In thêm classification nếu có
        cls = res.get('classification', {})
        if cls and 'f1' in cls:
            print(f"  {'':>18} rain F1={cls['f1']:.4f} Acc={cls['accuracy']:.4f} "
                  f"AUC={res.get('roc_auc', {}).get('auc', 'N/A')}")

    print('=' * 70)
    print(f"📄 Báo cáo: {out_json}")


if __name__ == '__main__':
    main()