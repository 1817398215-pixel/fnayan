import os
import numpy as np
import torch
import matplotlib.pyplot as plt


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    y_mean = np.mean(y_true)
    rrmse = (rmse / y_mean * 100.0) if y_mean != 0 else 0.0
    return r2, rmse, mae, rrmse


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    max_grad_norm=1.0,
    input_noise_std=0.005,
    gate_leaf_loss_weight=0.005,
    gate_leaf_target=0.82,
):
    model.train()
    total_loss = 0.0
    for leaf_spectra, soil_spectra, chlorophyll in train_loader:
        leaf_spectra, soil_spectra, chlorophyll = (
            leaf_spectra.to(device),
            soil_spectra.to(device),
            chlorophyll.to(device),
        )
        if input_noise_std and input_noise_std > 0:
            leaf_spectra = leaf_spectra + torch.randn_like(leaf_spectra) * input_noise_std
            soil_spectra = soil_spectra + torch.randn_like(soil_spectra) * input_noise_std

        optimizer.zero_grad()
        outputs, g = model(leaf_spectra, soil_spectra)
        loss = criterion(outputs, chlorophyll)

        if gate_leaf_loss_weight and gate_leaf_loss_weight > 0 and g.requires_grad:
            gate_target = torch.full_like(g, float(gate_leaf_target))
            loss = loss + gate_leaf_loss_weight * torch.mean((g - gate_target) ** 2)

        loss.backward()
        if max_grad_norm and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for leaf_spectra, soil_spectra, chlorophyll in val_loader:
            leaf_spectra, soil_spectra, chlorophyll = (
                leaf_spectra.to(device),
                soil_spectra.to(device),
                chlorophyll.to(device),
            )
            outputs, _ = model(leaf_spectra, soil_spectra)
            loss = criterion(outputs, chlorophyll)
            total_loss += loss.item()
    return total_loss / len(val_loader)


def test_model(model, test_loader, device):
    model.eval()
    predictions = []
    true_values = []
    g_values = []
    with torch.no_grad():
        for leaf_spectra, soil_spectra, chlorophyll in test_loader:
            leaf_spectra, soil_spectra = leaf_spectra.to(device), soil_spectra.to(device)
            outputs, g = model(leaf_spectra, soil_spectra)
            predictions.extend(outputs.cpu().numpy())
            true_values.extend(chlorophyll.numpy())
            g_values.extend(g.cpu().numpy())
    return np.array(predictions), np.array(true_values), np.array(g_values)


def compute_gate_statistics(g_vals):
    g_mean = np.mean(np.asarray(g_vals, dtype=np.float64), axis=1)
    soil_mean = 1.0 - g_mean
    leaf_ci = np.percentile(g_mean, [2.5, 97.5])
    soil_ci = np.percentile(soil_mean, [2.5, 97.5])
    return {
        'leaf_mean': float(np.mean(g_mean)),
        'leaf_std': float(np.std(g_mean)),
        'leaf_median': float(np.median(g_mean)),
        'leaf_ci95_low': float(leaf_ci[0]),
        'leaf_ci95_high': float(leaf_ci[1]),
        'soil_mean': float(np.mean(soil_mean)),
        'soil_std': float(np.std(soil_mean)),
        'soil_median': float(np.median(soil_mean)),
        'soil_ci95_low': float(soil_ci[0]),
        'soil_ci95_high': float(soil_ci[1]),
        'sample_leaf_g': g_mean,
        'sample_soil_g': soil_mean,
    }


def visualize_scatter_plot(y_true, y_pred, model_name, save_dir, show=False):
    plt.style.use('default')
    plt.figure(figsize=(8, 8))
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    plt.scatter(y_true, y_pred, c='steelblue', edgecolor='none', alpha=0.75, s=24, label='Samples')
    min_val = min(y_true.min(), y_pred.min()) * 0.95
    max_val = max(y_true.max(), y_pred.max()) * 1.05
    plt.plot([min_val, max_val], [min_val, max_val], 'k-', linewidth=1.2, label='1:1 line')
    if len(y_true) >= 2 and np.std(y_true) > 0:
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        fit_x = np.array([min_val, max_val])
        plt.plot(fit_x, slope * fit_x + intercept, 'r--', linewidth=1.2, label='Fitted line')
    r2, rmse, mae, rrmse = regression_metrics(y_true, y_pred)
    metrics_text = f'$R^2$ = {r2:.3f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nRRMSE = {rrmse:.2f}%'
    plt.text(
        0.05,
        0.95,
        metrics_text,
        transform=plt.gca().transAxes,
        fontsize=13,
        verticalalignment='top',
        horizontalalignment='left',
        bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='black', alpha=0.85),
    )
    plt.xlabel('Measured RLCC (10 × SPAD)', fontsize=14)
    plt.ylabel('Predicted RLCC (10 × SPAD)', fontsize=14)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(False)
    save_path = os.path.join(save_dir, f'scatter_plot_{model_name}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()
