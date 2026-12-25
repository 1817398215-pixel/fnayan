# training_utils.py
# Training, evaluation, and visualization utilities for DCAS-Net

import os
import numpy as np
import torch
import matplotlib.pyplot as plt


def regression_metrics(y_true, y_pred):
    """Compute R^2, RMSE, MAE, and RRMSE (%) on the 10 x SPAD scale (Eqs. 16-19)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    # Eq. (16): Coefficient of determination (R^2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    # Eq. (17): Root Mean Square Error (RMSE)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # Eq. (18): Mean Absolute Error (MAE)
    mae = np.mean(np.abs(y_true - y_pred))

    # Eq. (19): Relative Root Mean Square Error (RRMSE, %)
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
    gate_leaf_target=0.82
):
    """Train one epoch with primary Huber/MSE loss and gating regularization (Eqs. 11-12)."""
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

        # Eq. (11)-(12): L = L_Huber(y_hat, y) + lambda_g * mean((g - tau)^2)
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
    """Validate one epoch using the primary regression loss."""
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
    """Evaluate model on the test set and collect predictions, targets, and gating vectors g."""
    model.eval()
    predictions = []
    true_values = []
    g_values = []

    with torch.no_grad():
        for leaf_spectra, soil_spectra, chlorophyll in test_loader:
            leaf_spectra, soil_spectra = (
                leaf_spectra.to(device),
                soil_spectra.to(device),
            )
            outputs, g = model(leaf_spectra, soil_spectra)
            predictions.extend(outputs.cpu().numpy())
            true_values.extend(chlorophyll.numpy())
            g_values.extend(g.cpu().numpy())

    return np.array(predictions), np.array(true_values), np.array(g_values)


def compute_gate_statistics(g_vals):
    """Compute sample-level leaf (g) and soil (1 - g) gate statistics (Section 3.2)."""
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
    """Save measured vs. predicted scatter plot on the 10 x SPAD scale (Figure 13)."""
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

    metrics_text = (
        f'$R^2$ = {r2:.3f}\n'
        f'RMSE = {rmse:.4f}\n'
        f'MAE = {mae:.4f}\n'
        f'RRMSE = {rrmse:.2f}%'
    )
    plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes,
             fontsize=13, verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='black', alpha=0.85))

    plt.xlabel('Measured RLCC (10 × SPAD)', fontsize=14)
    plt.ylabel('Predicted RLCC (10 × SPAD)', fontsize=14)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(False)

    save_path = os.path.join(save_dir, f'scatter_plot_{model_name}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Scatter plot saved to: {save_path}")
    if show:
        plt.show()
    plt.close()


def visualize_results(y_true, y_pred, model_name, save_dir, show=False):
    """Save multi-panel diagnostic visualization for DCAS-Net predictions."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    plt.figure(figsize=(15, 10))

    # Scatter plot
    plt.subplot(2, 3, 1)
    plt.scatter(y_true, y_pred, alpha=0.6, s=20)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    plt.xlabel('Measured RLCC (10 × SPAD)')
    plt.ylabel('Predicted RLCC (10 × SPAD)')
    plt.title('Prediction vs Measured')
    plt.grid(True, alpha=0.3)

    # Residual plot
    plt.subplot(2, 3, 2)
    residuals = y_pred - y_true
    plt.scatter(y_true, residuals, alpha=0.6, s=20)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Measured RLCC (10 × SPAD)')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)

    # Histogram
    plt.subplot(2, 3, 3)
    plt.hist(y_true, bins=30, alpha=0.5, label='Measured', density=True, color='blue')
    plt.hist(y_pred, bins=30, alpha=0.5, label='Predicted', density=True, color='orange')
    plt.xlabel('RLCC (10 × SPAD)')
    plt.ylabel('Density')
    plt.title('Distribution Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Error distribution
    plt.subplot(2, 3, 4)
    plt.hist(residuals, bins=30, alpha=0.7, color='green')
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title('Error Distribution')
    plt.grid(True, alpha=0.3)

    # Sequence plot
    plt.subplot(2, 3, 5)
    indices = np.arange(len(y_true))
    plt.plot(indices, y_true, 'b-', label='Measured', alpha=0.7)
    plt.plot(indices, y_pred, 'r-', label='Predicted', alpha=0.7)
    plt.xlabel('Sample Index')
    plt.ylabel('RLCC (10 × SPAD)')
    plt.title('Measured vs Predicted Sequence')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Performance metrics text
    plt.subplot(2, 3, 6)
    plt.axis('off')
    r2, rmse, mae, rrmse = regression_metrics(y_true, y_pred)
    metrics_text = f"""
    Performance Metrics (10 x SPAD):

    R² Score: {r2:.4f}
    RMSE: {rmse:.4f}
    MAE: {mae:.4f}
    RRMSE: {rrmse:.2f}%

    Sample Count: {len(y_true)}
    True Range: [{y_true.min():.2f}, {y_true.max():.2f}]
    Pred Range: [{y_pred.min():.2f}, {y_pred.max():.2f}]
    """
    plt.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))

    plt.suptitle(f'DCAS-Net - {model_name} Results', fontsize=16)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'results_{model_name}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()

    return r2, rmse, mae, rrmse
