import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

from suppl_trainer import SplitDataCache, save_summary_tables
from training_utils import regression_metrics


def evaluate_ml_baselines(excel_path='data/dataset.xlsx', split_dir='', output_dir='outputs/baselines_ml', seed=42):
    cache = SplitDataCache(excel_path=excel_path, split_dir=split_dir, seed=seed)
    X_l_tr, X_l_va, X_l_te, X_s_tr, X_s_va, X_s_te, y_tr, y_va, y_te, scaler_y = cache.get_preprocessed(use_sg_filter=True)

    X_tr = np.hstack([X_l_tr, X_s_tr])
    X_va = np.hstack([X_l_va, X_s_va])
    X_te = np.hstack([X_l_te, X_s_te])
    y_tr_1d = y_tr.ravel()
    y_va_raw = scaler_y.inverse_transform(y_va).ravel()
    y_te_raw = scaler_y.inverse_transform(y_te).ravel()

    candidates = {
        'PLSR': [PLSRegression(n_components=n) for n in (5, 10, 15, 20, 25)],
        'SVR': [SVR(C=c, gamma='scale', epsilon=0.1) for c in (1.0, 5.0, 10.0, 20.0)],
        'RF': [RandomForestRegressor(n_estimators=n, max_depth=d, random_state=seed, n_jobs=-1) for n in (200, 400) for d in (None, 16)],
        'XGBoost': [XGBRegressor(n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1) for n in (300, 500) for d in (4, 6) for lr in (0.03, 0.05)],
    }

    rows = []
    for name, models in candidates.items():
        best_model = None
        best_val_rmse = float('inf')
        for m in models:
            m.fit(X_tr, y_tr_1d)
            va_pred = scaler_y.inverse_transform(np.asarray(m.predict(X_va)).reshape(-1, 1)).ravel()
            _, va_rmse, _, _ = regression_metrics(y_va_raw, va_pred)
            if va_rmse < best_val_rmse:
                best_val_rmse = va_rmse
                best_model = m

        te_pred = scaler_y.inverse_transform(np.asarray(best_model.predict(X_te)).reshape(-1, 1)).ravel()
        r2, rmse, mae, rrmse = regression_metrics(y_te_raw, te_pred)
        rows.append({
            'model': name,
            'r2': float(r2),
            'rmse': float(rmse),
            'mae': float(mae),
            'rrmse_percent': float(rrmse),
            'val_rmse': float(best_val_rmse),
            'best_params': json.dumps(best_model.get_params(), default=str),
        })

    save_summary_tables(rows, output_dir, 'summary_baselines_ml')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='outputs/baselines_ml')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    evaluate_ml_baselines(args.excel_path, args.split_dir, args.output_dir, args.seed)


if __name__ == '__main__':
    main()
