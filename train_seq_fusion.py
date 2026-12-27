import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import DCASNet as Model
from training_utils import (
    compute_gate_statistics,
    regression_metrics,
    test_model,
    train_epoch,
    validate_epoch,
    visualize_scatter_plot,
)


def add_bool_argument(parser, name, default, help_text):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f'--{name}', dest=name, action='store_true', help=help_text)
    group.add_argument(f'--no-{name}', dest=name, action='store_false', help=f'Disable {name}')
    parser.set_defaults(**{name: default})


def safe_filename(name):
    return ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in name)


def _looks_like_data_header(data):
    if data.shape[1] < 3:
        return False
    first = str(data.columns[0]).strip()
    second = data.columns[1]
    if first.lower() in {'soil', 'id', 'sample_id'} or str(second).strip().upper() == 'C':
        return False
    if '_' not in first:
        return False
    try:
        float(second)
        return True
    except (TypeError, ValueError):
        return False


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in {'.xlsx', '.xls'}:
        data = pd.read_excel(path)
        if _looks_like_data_header(data):
            return pd.read_excel(path, header=None)
        return data
    if ext == '.csv':
        data = pd.read_csv(path)
        if _looks_like_data_header(data):
            return pd.read_csv(path, header=None)
        return data
    raise ValueError(f"Unsupported data file type: {ext}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def samplewise_zscore(X, eps=1e-8):
    X = np.asarray(X, dtype=np.float32)
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (X - mean) / std


def make_run_name(args):
    if args.run_name:
        return safe_filename(args.run_name)
    parts = [f'dcas_net_{args.mode}', args.input_branch, args.protocol]
    parts.append('split' if args.split_dir else args.split_unit)
    if not args.use_sg_filter:
        parts.append('no_sg')
    if not args.use_gated_fusion:
        parts.append('no_gated_fusion')
    if not args.use_post_fusion_mlp:
        parts.append('no_post_mlp')
    if not args.use_gate_weight_feature:
        parts.append('no_gate_weight_feature')
    return safe_filename('_'.join(parts))


def parse_period_groups(data, col_idx=0, sep='_'):
    composite_ids = data.iloc[:, col_idx].astype(str).str.strip().values
    return np.array([sample_id.split(sep)[0] for sample_id in composite_ids])


def parse_sample_groups(data, col_idx=0):
    return data.iloc[:, col_idx].astype(str).str.strip().values


def parse_plant_groups(data, col_idx=0, sep='_'):
    composite_ids = data.iloc[:, col_idx].astype(str).str.strip().values
    plant_ids = []
    for sample_id in composite_ids:
        parts = sample_id.split(sep, 1)
        plant_ids.append(parts[1] if len(parts) > 1 else parts[0])
    return np.array(plant_ids)


def parse_plot_groups(data, plant_groups, plot_col=-1, sep='_', n_plots=10):
    if plot_col >= 0:
        if plot_col >= data.shape[1]:
            raise ValueError(f"--plot_col {plot_col} exceeds data width {data.shape[1]}")
        return data.iloc[:, plot_col].astype(str).str.strip().values

    if all(sep in pid for pid in plant_groups):
        return np.array([pid.split(sep, 1)[0] for pid in plant_groups])

    def _sort_key(val):
        try:
            return (0, int(val), '')
        except ValueError:
            return (1, 0, str(val))

    unique_plants = sorted(np.unique(plant_groups), key=_sort_key)
    if len(unique_plants) < n_plots:
        raise ValueError(f"Cannot form {n_plots} plots from {len(unique_plants)} unique plants.")
    plant_to_plot = {}
    for idx, pid in enumerate(unique_plants):
        plot_idx = min((idx * n_plots) // len(unique_plants) + 1, n_plots)
        plant_to_plot[pid] = f"Plot_{plot_idx:02d}"
    return np.array([plant_to_plot[pid] for pid in plant_groups])


def log_target_distribution(y_raw, train_indices, val_indices, test_indices):
    stats = {}
    for split_name, indices in [('train', train_indices), ('val', val_indices), ('test', test_indices)]:
        vals = y_raw[indices].reshape(-1)
        stats[split_name] = {
            'n': int(len(vals)),
            'mean': float(np.mean(vals)),
            'median': float(np.median(vals)),
            'std': float(np.std(vals)),
            'min': float(np.min(vals)),
            'max': float(np.max(vals)),
        }
    return stats


def verify_group_mutual_exclusivity(group_ids, train_indices, val_indices, test_indices, group_name='plant', allow_warning=False):
    if group_ids is None:
        return
    train_ids = np.unique(group_ids[train_indices])
    val_ids = np.unique(group_ids[val_indices])
    test_ids = np.unique(group_ids[test_indices])
    has_leakage = (
        len(np.intersect1d(train_ids, val_ids)) > 0
        or len(np.intersect1d(train_ids, test_ids)) > 0
        or len(np.intersect1d(val_ids, test_ids)) > 0
    )
    if has_leakage and not allow_warning:
        raise RuntimeError(f"{group_name}-ID leakage detected across train/val/test splits.")


def split_indices_by_plant(plant_groups, period_groups, test_size=0.2, val_size=0.2, random_state=42):
    unique_plants = np.unique(plant_groups)
    if len(unique_plants) < 3:
        raise ValueError("Fewer than 3 unique plants; cannot split into train/val/test.")
    train_val_plants, test_plants = train_test_split(
        unique_plants, test_size=test_size, random_state=random_state, shuffle=True
    )
    train_plants, val_plants = train_test_split(
        train_val_plants, test_size=val_size, random_state=random_state, shuffle=True
    )
    train_indices = np.where(np.isin(plant_groups, train_plants))[0]
    val_indices = np.where(np.isin(plant_groups, val_plants))[0]
    test_indices = np.where(np.isin(plant_groups, test_plants))[0]
    all_periods = set(np.unique(period_groups))
    for split_name, indices in [('train', train_indices), ('val', val_indices), ('test', test_indices)]:
        missing = all_periods - set(np.unique(period_groups[indices]))
        if missing:
            raise RuntimeError(f"Split '{split_name}' is missing growth stage(s): {sorted(missing)}")
    return train_indices, val_indices, test_indices


def split_train_val_indices(train_val_indices, val_size=0.2, random_state=42, sample_groups=None):
    if sample_groups is None:
        return train_test_split(train_val_indices, test_size=val_size, random_state=random_state, shuffle=True)
    train_val_sample_groups = np.unique(sample_groups[train_val_indices])
    train_groups, val_groups = train_test_split(
        train_val_sample_groups, test_size=val_size, random_state=random_state, shuffle=True
    )
    train_indices = train_val_indices[np.isin(sample_groups[train_val_indices], train_groups)]
    val_indices = train_val_indices[np.isin(sample_groups[train_val_indices], val_groups)]
    return train_indices, val_indices


def preprocess_split(
    X_leaf_train_raw,
    X_leaf_val_raw,
    X_leaf_test_raw,
    X_soil_train_raw,
    X_soil_val_raw,
    X_soil_test_raw,
    y_train_raw,
    y_val_raw,
    y_test_raw,
    use_sg_filter=True,
    sg_window=11,
    sg_poly=2,
    spectral_norm='sample',
    shuffle_soil=False,
    seed=42,
):
    X_leaf_train_s = X_leaf_train_raw.copy()
    X_leaf_val_s = X_leaf_val_raw.copy()
    X_leaf_test_s = X_leaf_test_raw.copy()
    X_soil_train_s = X_soil_train_raw.copy()
    X_soil_val_s = X_soil_val_raw.copy()
    X_soil_test_s = X_soil_test_raw.copy()

    if shuffle_soil:
        rng = np.random.RandomState(seed)
        X_soil_train_s = X_soil_train_s[rng.permutation(len(X_soil_train_s))]
        X_soil_val_s = X_soil_val_s[rng.permutation(len(X_soil_val_s))]
        X_soil_test_s = X_soil_test_s[rng.permutation(len(X_soil_test_s))]

    if use_sg_filter:
        X_leaf_train_s = savgol_filter(X_leaf_train_s, window_length=sg_window, polyorder=sg_poly, axis=1)
        X_leaf_val_s = savgol_filter(X_leaf_val_s, window_length=sg_window, polyorder=sg_poly, axis=1)
        X_leaf_test_s = savgol_filter(X_leaf_test_s, window_length=sg_window, polyorder=sg_poly, axis=1)
        X_soil_train_s = savgol_filter(X_soil_train_s, window_length=sg_window, polyorder=sg_poly, axis=1)
        X_soil_val_s = savgol_filter(X_soil_val_s, window_length=sg_window, polyorder=sg_poly, axis=1)
        X_soil_test_s = savgol_filter(X_soil_test_s, window_length=sg_window, polyorder=sg_poly, axis=1)

    if spectral_norm == 'sample':
        scaler_X_leaf = None
        scaler_X_soil = None
        X_leaf_train = samplewise_zscore(X_leaf_train_s)
        X_leaf_val = samplewise_zscore(X_leaf_val_s)
        X_leaf_test = samplewise_zscore(X_leaf_test_s)
        X_soil_train = samplewise_zscore(X_soil_train_s)
        X_soil_val = samplewise_zscore(X_soil_val_s)
        X_soil_test = samplewise_zscore(X_soil_test_s)
    else:
        scaler_X_leaf = StandardScaler()
        scaler_X_soil = StandardScaler()
        X_leaf_train = scaler_X_leaf.fit_transform(X_leaf_train_s)
        X_leaf_val = scaler_X_leaf.transform(X_leaf_val_s)
        X_leaf_test = scaler_X_leaf.transform(X_leaf_test_s)
        X_soil_train = scaler_X_soil.fit_transform(X_soil_train_s)
        X_soil_val = scaler_X_soil.transform(X_soil_val_s)
        X_soil_test = scaler_X_soil.transform(X_soil_test_s)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train_raw)
    y_val = scaler_y.transform(y_val_raw)
    y_test = scaler_y.transform(y_test_raw)

    return (
        X_leaf_train, X_leaf_val, X_leaf_test,
        X_soil_train, X_soil_val, X_soil_test,
        y_train, y_val, y_test,
        X_leaf_val_s, X_soil_val_s,
        X_leaf_test_s, X_soil_test_s,
        scaler_X_leaf, scaler_X_soil, scaler_y,
    )


def run_single_split(
    args,
    run_name,
    seed,
    device,
    X_leaf,
    X_soil,
    y,
    sample_ids,
    period_groups,
    train_indices,
    val_indices,
    test_indices,
    save_dir='outputs',
    extra_metadata=None,
    save_plot=True,
):
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    target_dist = log_target_distribution(y, train_indices, val_indices, test_indices)

    (
        X_leaf_train, X_leaf_val, X_leaf_test,
        X_soil_train, X_soil_val, X_soil_test,
        y_train, y_val, y_test,
        X_leaf_val_s, X_soil_val_s,
        X_leaf_test_s, X_soil_test_s,
        scaler_X_leaf, scaler_X_soil, scaler_y,
    ) = preprocess_split(
        X_leaf[train_indices], X_leaf[val_indices], X_leaf[test_indices],
        X_soil[train_indices], X_soil[val_indices], X_soil[test_indices],
        y[train_indices], y[val_indices], y[test_indices],
        use_sg_filter=args.use_sg_filter,
        sg_window=args.sg_window,
        sg_poly=args.sg_poly,
        spectral_norm=args.spectral_norm,
        shuffle_soil=(args.input_branch == 'leaf_shuffled_soil'),
        seed=seed,
    )

    train_data = TensorDataset(torch.FloatTensor(X_leaf_train), torch.FloatTensor(X_soil_train), torch.FloatTensor(y_train))
    val_data = TensorDataset(torch.FloatTensor(X_leaf_val), torch.FloatTensor(X_soil_val), torch.FloatTensor(y_val))
    test_data = TensorDataset(torch.FloatTensor(X_leaf_test), torch.FloatTensor(X_soil_test), torch.FloatTensor(y_test))

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=loader_generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    model = Model(
        spectral_dim=X_leaf_train.shape[1],
        d_model=args.dim,
        depth=args.depth,
        heads=args.heads,
        mlp_dim=args.mlp_dim,
        dropout=args.dropout,
        mode=args.mode,
        input_branch=args.input_branch,
        use_gated_fusion=args.use_gated_fusion,
        use_post_fusion_mlp=args.use_post_fusion_mlp,
        use_gate_weight_feature=args.use_gate_weight_feature,
        patch_size=args.patch_size,
        gate_leaf_prior=args.gate_leaf_prior,
    ).to(device)
    n_params = int(count_parameters(model))

    if args.loss == 'huber':
        criterion = nn.SmoothL1Loss(beta=args.huber_beta)
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience, min_lr=args.min_lr
    )

    save_path = os.path.join(save_dir, f'best_model_{run_name}.pth')
    config_save_path = os.path.join(save_dir, f'config_{run_name}.json')
    with open(config_save_path, 'w', encoding='utf-8') as f:
        config = vars(args).copy()
        config['seed'] = int(seed)
        config['model_name'] = 'DCAS-Net'
        config['resolved_run_name'] = run_name
        config['n_parameters'] = n_params
        if extra_metadata:
            config.update(extra_metadata)
        json.dump(config, f, ensure_ascii=False, indent=2)

    train_losses, val_losses, lrs = [], [], []
    if not args.test_only:
        best_val_loss = float('inf')
        best_epoch = -1
        patience_counter = 0

        for epoch in range(args.epochs):
            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                max_grad_norm=args.grad_clip,
                input_noise_std=args.input_noise_std,
                gate_leaf_loss_weight=args.gate_leaf_loss_weight,
                gate_leaf_target=args.gate_leaf_target,
            )
            val_loss = validate_epoch(model, val_loader, criterion, device)
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            lrs.append(current_lr)

            if val_loss < best_val_loss - args.min_delta:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                patience_counter = 0
                torch.save({
                    'epoch': best_epoch,
                    'best_val_loss': best_val_loss,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_X_leaf': scaler_X_leaf,
                    'scaler_X_soil': scaler_X_soil,
                    'scaler_y': scaler_y,
                    'spectral_norm': args.spectral_norm,
                    'args': vars(args),
                    'seed': int(seed),
                    'model_name': 'DCAS-Net',
                    'run_name': run_name,
                    'n_parameters': n_params,
                }, save_path)
            else:
                patience_counter += 1

            if args.patience > 0 and patience_counter >= args.patience:
                break

    checkpoint = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    scaler_y_loaded = checkpoint['scaler_y']

    if args.test_only:
        ckpt_norm = checkpoint.get('spectral_norm', 'band' if checkpoint.get('scaler_X_leaf') is not None else 'sample')
        if ckpt_norm == 'sample':
            X_leaf_val_eval = samplewise_zscore(X_leaf_val_s)
            X_soil_val_eval = samplewise_zscore(X_soil_val_s)
            X_leaf_test_eval = samplewise_zscore(X_leaf_test_s)
            X_soil_test_eval = samplewise_zscore(X_soil_test_s)
        else:
            X_leaf_val_eval = checkpoint['scaler_X_leaf'].transform(X_leaf_val_s)
            X_soil_val_eval = checkpoint['scaler_X_soil'].transform(X_soil_val_s)
            X_leaf_test_eval = checkpoint['scaler_X_leaf'].transform(X_leaf_test_s)
            X_soil_test_eval = checkpoint['scaler_X_soil'].transform(X_soil_test_s)
        y_val_eval = scaler_y_loaded.transform(y[val_indices])
        y_test_eval = scaler_y_loaded.transform(y[test_indices])
        eval_val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_leaf_val_eval), torch.FloatTensor(X_soil_val_eval), torch.FloatTensor(y_val_eval)),
            batch_size=args.batch_size,
            shuffle=False,
        )
        eval_test_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_leaf_test_eval), torch.FloatTensor(X_soil_test_eval), torch.FloatTensor(y_test_eval)),
            batch_size=args.batch_size,
            shuffle=False,
        )
    else:
        eval_val_loader = val_loader
        eval_test_loader = test_loader

    y_val_pred, y_val_true, g_val = test_model(model, eval_val_loader, device)
    y_val_true = scaler_y_loaded.inverse_transform(y_val_true)
    y_val_pred = scaler_y_loaded.inverse_transform(y_val_pred)
    val_r2, val_rmse, val_mae, val_rrmse = regression_metrics(y_val_true, y_val_pred)
    val_gate_stats = compute_gate_statistics(g_val)

    y_pred, y_true, g_vals = test_model(model, eval_test_loader, device)
    y_true = scaler_y_loaded.inverse_transform(y_true)
    y_pred = scaler_y_loaded.inverse_transform(y_pred)
    r2, rmse, mae, rrmse = regression_metrics(y_true, y_pred)
    gate_stats = compute_gate_statistics(g_vals)

    print(
        f"[{run_name}] Val: R2={val_r2:.4f}, RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, RRMSE={val_rrmse:.2f}% | "
        f"Test: R2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}, RRMSE={rrmse:.2f}%"
    )

    results_df = pd.DataFrame({
        'Sample_ID': sample_ids[test_indices],
        'Growth_Stage': period_groups[test_indices],
        'True_RLCC_10xSPAD': y_true.flatten(),
        'Predicted_RLCC_10xSPAD': y_pred.flatten(),
        'Gate_Weight_Leaf_g': gate_stats['sample_leaf_g'].flatten(),
        'Gate_Weight_Soil_1_minus_g': gate_stats['sample_soil_g'].flatten(),
    })
    csv_save_path = os.path.join(save_dir, f'predictions_with_weights_{run_name}.csv')
    results_df.to_csv(csv_save_path, index=False, encoding='utf-8-sig')

    metrics_save_path = os.path.join(save_dir, f'metrics_{run_name}.json')
    best_val_loss_value = checkpoint.get('best_val_loss')
    metrics = {
        'model_name': 'DCAS-Net',
        'tag': run_name,
        'protocol': args.protocol,
        'seed': int(seed),
        'r2': float(r2),
        'rmse': float(rmse),
        'rmse_spad': float(rmse / 10.0),
        'mae': float(mae),
        'mae_spad': float(mae / 10.0),
        'rrmse_percent': float(rrmse),
        'val_r2': float(val_r2),
        'val_rmse': float(val_rmse),
        'val_rmse_spad': float(val_rmse / 10.0),
        'val_mae': float(val_mae),
        'val_mae_spad': float(val_mae / 10.0),
        'val_rrmse_percent': float(val_rrmse),
        'val_gate_weight_mean': val_gate_stats['leaf_mean'],
        'val_gate_weight_std': val_gate_stats['leaf_std'],
        'best_epoch': int(checkpoint.get('epoch', -1)),
        'best_val_loss': None if best_val_loss_value is None else float(best_val_loss_value),
        'n_train': int(len(train_indices)),
        'n_val': int(len(val_indices)),
        'n_test': int(len(test_indices)),
        'n_parameters': int(checkpoint.get('n_parameters', n_params)),
        'target_distribution': target_dist,
        'mode': args.mode,
        'input_branch': args.input_branch,
        'patch_size': int(args.patch_size),
        'gate_leaf_prior': float(args.gate_leaf_prior),
        'gate_leaf_loss_weight': float(args.gate_leaf_loss_weight),
        'gate_leaf_target': float(args.gate_leaf_target),
        'dim': int(args.dim),
        'depth': int(args.depth),
        'heads': int(args.heads),
        'mlp_dim': int(args.mlp_dim),
        'dropout': float(args.dropout),
        'loss': args.loss,
        'huber_beta': float(args.huber_beta),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'grad_clip': float(args.grad_clip),
        'input_noise_std': float(args.input_noise_std),
        'use_sg_filter': bool(args.use_sg_filter),
        'sg_window': int(args.sg_window),
        'sg_poly': int(args.sg_poly),
        'spectral_norm': args.spectral_norm,
        'use_gated_fusion': bool(args.use_gated_fusion),
        'use_post_fusion_mlp': bool(args.use_post_fusion_mlp),
        'use_gate_weight_feature': bool(args.use_gate_weight_feature),
        'gate_weight_mean': gate_stats['leaf_mean'],
        'gate_weight_std': gate_stats['leaf_std'],
        'gate_weight_median': gate_stats['leaf_median'],
        'gate_weight_ci95': [gate_stats['leaf_ci95_low'], gate_stats['leaf_ci95_high']],
        'soil_weight_mean': gate_stats['soil_mean'],
        'soil_weight_median': gate_stats['soil_median'],
        'soil_weight_ci95': [gate_stats['soil_ci95_low'], gate_stats['soil_ci95_high']],
    }
    if extra_metadata:
        metrics.update(extra_metadata)

    with open(metrics_save_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    if save_plot:
        visualize_scatter_plot(y_true, y_pred, run_name, save_dir)

    if not args.test_only:
        loss_history_path = os.path.join(save_dir, f'loss_history_{run_name}.csv')
        pd.DataFrame({'train_loss': train_losses, 'val_loss': val_losses, 'lr': lrs}).to_csv(
            loss_history_path, index=False
        )

    return metrics


def aggregate_metric_list(records):
    summary = {}
    for key in ('r2', 'rmse', 'rmse_spad', 'mae', 'mae_spad', 'rrmse_percent'):
        vals = np.array([r[key] for r in records], dtype=np.float64)
        summary[f'{key}_mean'] = float(np.mean(vals))
        summary[f'{key}_std'] = float(np.std(vals, ddof=0))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', type=str, default='')
    parser.add_argument('--protocol', type=str, default='main', choices=['main', 'loso', 'cross_plot'])
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--train_filename', type=str, default='train.xlsx')
    parser.add_argument('--val_filename', type=str, default='val.xlsx')
    parser.add_argument('--test_filename', type=str, default='test.xlsx')
    parser.add_argument('--save_dir', type=str, default='outputs')
    parser.add_argument('--id_col', type=int, default=0)
    parser.add_argument('--target_col', type=int, default=1)
    parser.add_argument('--leaf_start_col', type=int, default=2)
    parser.add_argument('--leaf_end_col', type=int, default=206)
    parser.add_argument('--soil_start_col', type=int, default=207)
    parser.add_argument('--soil_end_col', type=int, default=411)
    parser.add_argument('--sample_id_check_col', type=int, default=206)
    parser.add_argument('--plot_col', type=int, default=-1)
    parser.add_argument('--n_plots', type=int, default=10)
    parser.add_argument('--n_plot_folds', type=int, default=5)
    parser.add_argument('--loso_seeds', type=str, default='42,2024,2025')
    parser.add_argument('--loso_fold', type=int, default=-1)
    parser.add_argument('--plot_fold', type=int, default=-1)
    parser.add_argument('--group_sep', type=str, default='_')
    parser.add_argument('--split_unit', type=str, default='plant', choices=['plant', 'sample', 'row'])
    parser.add_argument('--mode', type=str, default='CAF', choices=['ViT', 'CAF', 'skip_add', 'skip_proj_add', 'skip_gated', 'skip_dense'])
    parser.add_argument('--input_branch', type=str, default='both', choices=['both', 'leaf', 'soil', 'leaf_leaf', 'leaf_shuffled_soil'])
    parser.add_argument('--dim', type=int, default=256)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--mlp_dim', type=int, default=512)
    parser.add_argument('--patch_size', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.35)
    parser.add_argument('--gate_leaf_prior', type=float, default=0.8)
    parser.add_argument('--gate_leaf_loss_weight', type=float, default=0.005)
    parser.add_argument('--gate_leaf_target', type=float, default=0.82)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--loss', type=str, default='huber', choices=['mse', 'huber'])
    parser.add_argument('--huber_beta', type=float, default=0.5)
    parser.add_argument('--patience', type=int, default=0)
    parser.add_argument('--min_delta', type=float, default=1e-5)
    parser.add_argument('--lr_factor', type=float, default=0.7)
    parser.add_argument('--lr_patience', type=int, default=20)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--input_noise_std', type=float, default=0.005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--val_size', type=float, default=0.2)
    add_bool_argument(parser, 'use_sg_filter', True, 'Apply Savitzky-Golay filter')
    parser.add_argument('--sg_window', type=int, default=11)
    parser.add_argument('--sg_poly', type=int, default=2)
    parser.add_argument('--spectral_norm', type=str, default='sample', choices=['sample', 'band'])
    add_bool_argument(parser, 'use_gated_fusion', True, 'Use dynamic gated weighted fusion')
    add_bool_argument(parser, 'use_post_fusion_mlp', True, 'Use Post-Fusion MLP')
    add_bool_argument(parser, 'use_gate_weight_feature', True, 'Use gate weight feature in regression head')
    add_bool_argument(parser, 'test_only', False, 'Run evaluation only')
    args = parser.parse_args()

    if args.patch_size < 1:
        raise ValueError('--patch_size must be >= 1')
    if args.dim % args.heads != 0:
        raise ValueError(f'--dim ({args.dim}) must be divisible by --heads ({args.heads})')
    if args.huber_beta <= 0:
        raise ValueError('--huber_beta must be > 0')
    if not 0.0 < args.gate_leaf_prior < 1.0:
        raise ValueError('--gate_leaf_prior must be between 0 and 1')
    if not 0.0 <= args.gate_leaf_target <= 1.0:
        raise ValueError('--gate_leaf_target must be between 0 and 1')
    if args.use_sg_filter and (args.sg_window % 2 == 0 or args.sg_window <= args.sg_poly):
        raise ValueError('--sg_window must be an odd integer greater than --sg_poly')

    run_name = make_run_name(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predefined_split = bool(args.split_dir) and args.protocol == 'main'

    if predefined_split:
        train_df = load_table(os.path.join(args.split_dir, args.train_filename))
        val_df = load_table(os.path.join(args.split_dir, args.val_filename))
        test_df = load_table(os.path.join(args.split_dir, args.test_filename))
        data = pd.concat([train_df, val_df, test_df], ignore_index=True)
        predefined_train_indices = np.arange(0, len(train_df))
        predefined_val_indices = np.arange(len(train_df), len(train_df) + len(val_df))
        predefined_test_indices = np.arange(len(train_df) + len(val_df), len(data))
    else:
        if not os.path.exists(args.excel_path):
            print(f"Error: cannot find data file {args.excel_path}")
            sys.exit(1)
        data = load_table(args.excel_path)

    sample_ids = parse_sample_groups(data, args.id_col)
    plant_ids = parse_plant_groups(data, col_idx=args.id_col, sep=args.group_sep)
    group_ids = plant_ids if args.split_unit == 'plant' else (sample_ids if args.split_unit == 'sample' else None)

    X_leaf = data.iloc[:, args.leaf_start_col:args.leaf_end_col].to_numpy(dtype=np.float32)
    X_soil = data.iloc[:, args.soil_start_col:args.soil_end_col].to_numpy(dtype=np.float32)
    y = data.iloc[:, args.target_col].to_numpy(dtype=np.float32).reshape(-1, 1)
    period_groups = parse_period_groups(data, col_idx=args.id_col, sep=args.group_sep)

    os.makedirs(args.save_dir, exist_ok=True)

    if args.protocol == 'main':
        if predefined_split:
            train_indices, val_indices, test_indices = (
                predefined_train_indices, predefined_val_indices, predefined_test_indices
            )
        else:
            train_indices, val_indices, test_indices = split_indices_by_plant(
                plant_groups=group_ids,
                period_groups=period_groups,
                test_size=args.test_size,
                val_size=args.val_size,
                random_state=args.seed,
            )
        verify_group_mutual_exclusivity(
            group_ids, train_indices, val_indices, test_indices,
            group_name=args.split_unit, allow_warning=(predefined_split and args.split_unit == 'plant'),
        )
        run_single_split(
            args=args, run_name=run_name, seed=args.seed, device=device,
            X_leaf=X_leaf, X_soil=X_soil, y=y, sample_ids=sample_ids, period_groups=period_groups,
            train_indices=train_indices, val_indices=val_indices, test_indices=test_indices,
            save_dir=args.save_dir, save_plot=True,
        )
        return

    if args.protocol == 'loso':
        unique_stages = np.unique(period_groups)
        seeds = [int(s.strip()) for s in args.loso_seeds.split(',') if s.strip()] or [args.seed]
        fold_indices = [args.loso_fold] if args.loso_fold >= 0 else list(range(len(unique_stages)))
        loso_summary = {'protocol': 'loso', 'seeds': seeds, 'folds': {}}
        all_fold_means = []

        for fold_idx in fold_indices:
            test_stage = unique_stages[fold_idx]
            train_val_indices = np.where(period_groups != test_stage)[0]
            test_indices = np.where(period_groups == test_stage)[0]
            assert len(np.intersect1d(period_groups[train_val_indices], period_groups[test_indices])) == 0
            seed_records = []
            for s in seeds:
                train_indices, val_indices = split_train_val_indices(
                    train_val_indices, val_size=args.val_size, random_state=s, sample_groups=plant_ids
                )
                assert len(np.intersect1d(np.unique(plant_ids[train_indices]), np.unique(plant_ids[val_indices]))) == 0
                fold_run_name = safe_filename(f"{run_name}_fold{fold_idx}_stage{test_stage}_seed{s}")
                fold_metrics = run_single_split(
                    args=args, run_name=fold_run_name, seed=s, device=device,
                    X_leaf=X_leaf, X_soil=X_soil, y=y, sample_ids=sample_ids, period_groups=period_groups,
                    train_indices=train_indices, val_indices=val_indices, test_indices=test_indices,
                    save_dir=args.save_dir, extra_metadata={'loso_fold': int(fold_idx), 'held_out_stage': str(test_stage)},
                    save_plot=False,
                )
                seed_records.append(fold_metrics)

            fold_agg = aggregate_metric_list(seed_records)
            fold_agg['held_out_stage'] = str(test_stage)
            loso_summary['folds'][f'G{fold_idx + 1}_fold{fold_idx}'] = fold_agg
            all_fold_means.append({
                'r2': fold_agg['r2_mean'],
                'rmse': fold_agg['rmse_mean'],
                'rmse_spad': fold_agg['rmse_spad_mean'],
                'mae': fold_agg['mae_mean'],
                'mae_spad': fold_agg['mae_spad_mean'],
                'rrmse_percent': fold_agg['rrmse_percent_mean'],
            })

        loso_summary['overall_mean'] = aggregate_metric_list(all_fold_means)
        with open(os.path.join(args.save_dir, f'summary_loso_{run_name}.json'), 'w', encoding='utf-8') as f:
            json.dump(loso_summary, f, ensure_ascii=False, indent=2)
        return

    if args.protocol == 'cross_plot':
        plot_ids = parse_plot_groups(data, plant_groups=plant_ids, plot_col=args.plot_col, sep=args.group_sep, n_plots=args.n_plots)
        unique_plots = np.unique(plot_ids)
        rng = np.random.RandomState(args.seed)
        plot_folds = np.array_split(rng.permutation(unique_plots), args.n_plot_folds)
        fold_indices = [args.plot_fold] if args.plot_fold >= 0 else list(range(len(plot_folds)))
        cross_plot_summary = {'protocol': 'cross_plot', 'seed': int(args.seed), 'folds': {}}
        fold_records = []

        for fold_idx in fold_indices:
            test_plots = plot_folds[fold_idx]
            train_val_indices = np.where(~np.isin(plot_ids, test_plots))[0]
            test_indices = np.where(np.isin(plot_ids, test_plots))[0]
            train_indices, val_indices = split_train_val_indices(
                train_val_indices, val_size=args.val_size, random_state=args.seed, sample_groups=plant_ids
            )
            assert len(np.intersect1d(np.unique(plot_ids[train_val_indices]), np.unique(plot_ids[test_indices]))) == 0
            verify_group_mutual_exclusivity(plant_ids, train_indices, val_indices, test_indices, group_name='plant')

            fold_run_name = safe_filename(f"{run_name}_D{fold_idx + 1}")
            fold_metrics = run_single_split(
                args=args, run_name=fold_run_name, seed=args.seed, device=device,
                X_leaf=X_leaf, X_soil=X_soil, y=y, sample_ids=sample_ids, period_groups=period_groups,
                train_indices=train_indices, val_indices=val_indices, test_indices=test_indices,
                save_dir=args.save_dir,
                extra_metadata={'cross_plot_fold': f'D{fold_idx + 1}', 'held_out_plots': [str(p) for p in test_plots]},
                save_plot=False,
            )
            cross_plot_summary['folds'][f'D{fold_idx + 1}'] = fold_metrics
            fold_records.append(fold_metrics)

        cross_plot_summary['overall_mean_std'] = aggregate_metric_list(fold_records)
        with open(os.path.join(args.save_dir, f'summary_cross_plot_{run_name}.json'), 'w', encoding='utf-8') as f:
            json.dump(cross_plot_summary, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
