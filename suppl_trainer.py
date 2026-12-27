import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models import DCASNet
from train_seq_fusion import (
    count_parameters,
    load_table,
    parse_period_groups,
    parse_plant_groups,
    preprocess_split,
    set_seed,
    split_indices_by_plant,
)
from training_utils import compute_gate_statistics, regression_metrics, test_model, train_epoch, validate_epoch


def parse_int_list(value):
    return [int(x.strip()) for x in str(value).split(',') if x.strip()]


class SplitDataCache:
    def __init__(self, excel_path='data/dataset.xlsx', split_dir='', seed=42):
        self.excel_path = excel_path
        self.split_dir = split_dir
        self.seed = seed
        self._load()

    def _load(self):
        if self.split_dir and os.path.isdir(self.split_dir):
            tr = load_table(os.path.join(self.split_dir, 'train.xlsx'))
            va = load_table(os.path.join(self.split_dir, 'val.xlsx'))
            te = load_table(os.path.join(self.split_dir, 'test.xlsx'))
            self.X_leaf_tr = tr.iloc[:, 2:206].to_numpy(dtype=np.float32)
            self.X_soil_tr = tr.iloc[:, 207:411].to_numpy(dtype=np.float32)
            self.y_tr = tr.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
            self.X_leaf_va = va.iloc[:, 2:206].to_numpy(dtype=np.float32)
            self.X_soil_va = va.iloc[:, 207:411].to_numpy(dtype=np.float32)
            self.y_va = va.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
            self.X_leaf_te = te.iloc[:, 2:206].to_numpy(dtype=np.float32)
            self.X_soil_te = te.iloc[:, 207:411].to_numpy(dtype=np.float32)
            self.y_te = te.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
        else:
            df = load_table(self.excel_path)
            plant_ids = parse_plant_groups(df, col_idx=0, sep='_')
            period_groups = parse_period_groups(df, col_idx=0, sep='_')
            tr_idx, va_idx, te_idx = split_indices_by_plant(plant_ids, period_groups, 0.2, 0.2, self.seed)
            X_leaf = df.iloc[:, 2:206].to_numpy(dtype=np.float32)
            X_soil = df.iloc[:, 207:411].to_numpy(dtype=np.float32)
            y = df.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
            self.X_leaf_tr, self.X_leaf_va, self.X_leaf_te = X_leaf[tr_idx], X_leaf[va_idx], X_leaf[te_idx]
            self.X_soil_tr, self.X_soil_va, self.X_soil_te = X_soil[tr_idx], X_soil[va_idx], X_soil[te_idx]
            self.y_tr, self.y_va, self.y_te = y[tr_idx], y[va_idx], y[te_idx]

    def get_preprocessed(self, use_sg_filter=True, shuffle_soil=False, seed=42):
        res = preprocess_split(
            self.X_leaf_tr, self.X_leaf_va, self.X_leaf_te,
            self.X_soil_tr, self.X_soil_va, self.X_soil_te,
            self.y_tr, self.y_va, self.y_te,
            use_sg_filter=use_sg_filter,
            sg_window=11,
            sg_poly=2,
            spectral_norm='sample',
            shuffle_soil=shuffle_soil,
            seed=seed,
        )
        return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8], res[15]


def profile_model(model, device, spectral_dim=204, n_warmup=20, n_runs=100):
    n_params = int(count_parameters(model))
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 2)
    x_leaf = torch.randn(1, spectral_dim, device=device)
    x_soil = torch.randn(1, spectral_dim, device=device)
    flops = 0
    hooks = []

    def linear_hook(mod, inp, out):
        nonlocal flops
        in_f = mod.in_features
        out_f = mod.out_features
        batch = inp[0].numel() // in_f
        flops += 2 * batch * in_f * out_f

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(x_leaf, x_soil)
    for h in hooks:
        h.remove()

    with torch.no_grad():
        for _ in range(n_warmup):
            model(x_leaf, x_soil)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x_leaf, x_soil)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    return {
        'n_parameters': n_params,
        'params_m': round(n_params / 1e6, 4),
        'flops': int(flops),
        'flops_m': round(flops / 1e6, 3),
        'model_size_mb': round(model_size_mb, 3),
        'latency_ms': round(latency_ms, 4),
    }


def save_summary_tables(rows, output_dir, prefix):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f'{prefix}.csv'
    json_path = out_dir / f'{prefix}.json'
    if rows:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, '') for k in fieldnames})
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return csv_path, json_path


def run_single_experiment(
    spec,
    output_dir,
    data_cache=None,
    device=None,
    profile_only=False,
    skip_existing=True,
    save_checkpoint=False,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_id = spec['exp_id']
    seed = int(spec.get('seed', 42))
    rec_path = out_dir / f'{exp_id}_seed{seed}.json'

    if skip_existing and rec_path.exists():
        with open(rec_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    set_seed(seed)
    dev = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    skip_mode = spec.get('skip_mode', 'caf')
    input_branch = spec.get('input_branch', 'both')
    use_gated = spec.get('fusion_type', 'gated') == 'gated' and spec.get('use_gated_fusion', True)
    use_post_mlp = spec.get('use_post_fusion_mlp', True)
    use_gate_feat = spec.get('use_gate_weight_feature', True)
    use_sg = spec.get('use_sg_filter', True)
    gate_prior = float(spec.get('gate_leaf_prior', 0.8))
    gate_weight = float(spec.get('gate_leaf_loss_weight', 0.005))
    gate_target = float(spec.get('gate_leaf_target', 0.82))
    epochs = int(spec.get('epochs', 200))

    model = DCASNet(
        spectral_dim=204,
        d_model=int(spec.get('dim', 256)),
        depth=int(spec.get('depth', 6)),
        heads=int(spec.get('heads', 4)),
        mlp_dim=int(spec.get('mlp_dim', 512)),
        dropout=float(spec.get('dropout', 0.35)),
        mode=skip_mode,
        input_branch=input_branch,
        use_gated_fusion=use_gated,
        use_post_fusion_mlp=use_post_mlp,
        use_gate_weight_feature=use_gate_feat,
        patch_size=int(spec.get('patch_size', 4)),
        gate_leaf_prior=gate_prior,
    ).to(dev)

    prof = profile_model(model, dev)
    rec = {
        'exp_id': exp_id,
        'group': spec.get('group', ''),
        'label': spec.get('label', exp_id),
        'seed': seed,
        'gate_leaf_prior': gate_prior,
        'gate_leaf_loss_weight': gate_weight,
        'gate_leaf_target': gate_target,
        'status': 'ok',
        **prof,
    }

    if profile_only:
        with open(rec_path, 'w', encoding='utf-8') as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        return rec

    X_l_tr, X_l_va, X_l_te, X_s_tr, X_s_va, X_s_te, y_tr, y_va, y_te, scaler_y = data_cache.get_preprocessed(
        use_sg_filter=use_sg,
        shuffle_soil=(input_branch == 'leaf_shuffled_soil'),
        seed=seed,
    )

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_l_tr), torch.FloatTensor(X_s_tr), torch.FloatTensor(y_tr)),
        batch_size=int(spec.get('batch_size', 32)),
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_l_va), torch.FloatTensor(X_s_va), torch.FloatTensor(y_va)),
        batch_size=int(spec.get('batch_size', 32)),
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_l_te), torch.FloatTensor(X_s_te), torch.FloatTensor(y_te)),
        batch_size=int(spec.get('batch_size', 32)),
        shuffle=False,
    )

    criterion = nn.SmoothL1Loss(beta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(spec.get('lr', 3e-4)), weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=20, min_lr=1e-6)

    best_val_loss = float('inf')
    best_state = None
    best_epoch = -1
    t_start = time.perf_counter()

    for epoch in range(epochs):
        train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            dev,
            max_grad_norm=1.0,
            input_noise_std=0.005,
            gate_leaf_loss_weight=gate_weight,
            gate_leaf_target=gate_target,
        )
        val_loss = validate_epoch(model, val_loader, criterion, dev)
        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time_per_epoch = (time.perf_counter() - t_start) / max(epochs, 1)
    model.load_state_dict(best_state)

    if save_checkpoint:
        torch.save({'model_state_dict': best_state, 'epoch': best_epoch}, out_dir / f'{exp_id}_seed{seed}.pth')

    y_va_pred, y_va_true, g_va = test_model(model, val_loader, dev)
    y_va_true = scaler_y.inverse_transform(y_va_true)
    y_va_pred = scaler_y.inverse_transform(y_va_pred)
    va_r2, va_rmse, va_mae, va_rrmse = regression_metrics(y_va_true, y_va_pred)
    va_g = compute_gate_statistics(g_va)

    y_te_pred, y_te_true, g_te = test_model(model, test_loader, dev)
    y_te_true = scaler_y.inverse_transform(y_te_true)
    y_te_pred = scaler_y.inverse_transform(y_te_pred)
    te_r2, te_rmse, te_mae, te_rrmse = regression_metrics(y_te_true, y_te_pred)
    te_g = compute_gate_statistics(g_te)

    rec.update({
        'best_epoch': best_epoch,
        'train_time_per_epoch_s': round(train_time_per_epoch, 3),
        'val_r2': float(va_r2),
        'val_rmse': float(va_rmse),
        'val_mae': float(va_mae),
        'val_rrmse_percent': float(va_rrmse),
        'val_gate_weight_mean': va_g['leaf_mean'],
        'val_gate_weight_std': va_g['leaf_std'],
        'r2': float(te_r2),
        'rmse': float(te_rmse),
        'mae': float(te_mae),
        'rrmse_percent': float(te_rrmse),
        'gate_weight_mean': te_g['leaf_mean'],
        'gate_weight_std': te_g['leaf_std'],
    })

    with open(rec_path, 'w', encoding='utf-8') as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return rec
