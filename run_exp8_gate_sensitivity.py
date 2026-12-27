import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from suppl_trainer import SplitDataCache, parse_int_list, run_single_experiment, save_summary_tables


EXP8_CONFIGS = [
    {'exp_id': 'exp8_default_p080_w0005_t082', 'group': 'default', 'label': 'Default (π0=0.80, λg=0.005, τ=0.82)', 'gate_leaf_prior': 0.80, 'gate_leaf_loss_weight': 0.005, 'gate_leaf_target': 0.82},
    {'exp_id': 'exp8a_prior_020', 'group': 'prior_sweep', 'label': 'Init Prior π0=0.20 (Soil-Biased)', 'gate_leaf_prior': 0.20, 'gate_leaf_loss_weight': 0.005, 'gate_leaf_target': 0.82},
    {'exp_id': 'exp8a_prior_050', 'group': 'prior_sweep', 'label': 'Init Prior π0=0.50 (Neutral)', 'gate_leaf_prior': 0.50, 'gate_leaf_loss_weight': 0.005, 'gate_leaf_target': 0.82},
    {'exp_id': 'exp8b_weight_0000', 'group': 'weight_sweep', 'label': 'Reg Weight λg=0.0 (No Reg)', 'gate_leaf_prior': 0.80, 'gate_leaf_loss_weight': 0.0, 'gate_leaf_target': 0.82},
    {'exp_id': 'exp8b_weight_0100', 'group': 'weight_sweep', 'label': 'Reg Weight λg=0.10', 'gate_leaf_prior': 0.80, 'gate_leaf_loss_weight': 0.10, 'gate_leaf_target': 0.82},
    {'exp_id': 'exp8c_target_050', 'group': 'target_sweep', 'label': 'Reg Target τ=0.50 (Neutral)', 'gate_leaf_prior': 0.80, 'gate_leaf_loss_weight': 0.005, 'gate_leaf_target': 0.50},
    {'exp_id': 'exp8c_target_095', 'group': 'target_sweep', 'label': 'Reg Target τ=0.95', 'gate_leaf_prior': 0.80, 'gate_leaf_loss_weight': 0.005, 'gate_leaf_target': 0.95},
    {'exp_id': 'exp8d_unbiased_neutral_noreg', 'group': 'unbiased_control', 'label': 'Unbiased Control (π0=0.50, λg=0.0)', 'gate_leaf_prior': 0.50, 'gate_leaf_loss_weight': 0.0, 'gate_leaf_target': 0.50},
    {'exp_id': 'exp8d_soil_biased_noreg', 'group': 'unbiased_control', 'label': 'Soil-Biased Control (π0=0.20, λg=0.0)', 'gate_leaf_prior': 0.20, 'gate_leaf_loss_weight': 0.0, 'gate_leaf_target': 0.50},
]


def _extract_curve(rows, group_name, x_key):
    subset = [r for r in rows if r.get('status') == 'ok' and r.get('group') in {group_name, 'default'} and 'val_r2' in r]
    by_x = {}
    for r in subset:
        by_x.setdefault(float(r[x_key]), []).append(r)
    xs = sorted(by_x.keys())
    r2s = [np.mean([x['val_r2'] for x in by_x[v]]) for v in xs]
    rmses = [np.mean([x['val_rmse'] for x in by_x[v]]) for v in xs]
    g_means = [np.mean([x['val_gate_weight_mean'] for x in by_x[v]]) for v in xs]
    g_stds = [np.mean([x['val_gate_weight_std'] for x in by_x[v]]) for v in xs]
    return xs, r2s, rmses, g_means, g_stds


def plot_exp8_results(rows, output_dir):
    ok_rows = [r for r in rows if r.get('status') == 'ok' and 'val_r2' in r]
    if not ok_rows:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=300)
    panels = [
        ('prior_sweep', 'gate_leaf_prior', r'Init Prior $\pi_0$', 0.80),
        ('weight_sweep', 'gate_leaf_loss_weight', r'Reg Weight $\lambda_g$', 0.005),
        ('target_sweep', 'gate_leaf_target', r'Reg Target $\tau$', 0.82),
    ]
    for col, (grp, x_key, xlabel, default_x) in enumerate(panels):
        xs, r2s, rmses, g_means, g_stds = _extract_curve(ok_rows, grp, x_key)
        if not xs:
            continue
        ax_top = axes[0, col]
        ax_top.plot(xs, r2s, 'o-', color='#4C72B0', linewidth=2, markersize=6)
        ax_top.axvline(default_x, color='#C44E52', linestyle='--', linewidth=1.2, alpha=0.8)
        ax_top.set_xlabel(xlabel, fontsize=10)
        ax_top.set_ylabel(r'Validation $R^2$', color='#4C72B0', fontsize=10)
        ax_top.grid(True, linestyle='--', alpha=0.35)

        ax_rmse = ax_top.twinx()
        ax_rmse.plot(xs, rmses, 's--', color='#DD8452', linewidth=1.8, markersize=5)
        ax_rmse.set_ylabel('Validation RMSE (10×SPAD)', color='#DD8452', fontsize=10)

        ax_bot = axes[1, col]
        ax_bot.errorbar(xs, g_means, yerr=g_stds, fmt='o-', color='#55A868', capsize=4, linewidth=2)
        ax_bot.axhline(0.5, color='gray', linestyle=':', linewidth=1.1)
        ax_bot.axvline(default_x, color='#C44E52', linestyle='--', linewidth=1.2, alpha=0.8)
        ax_bot.set_xlabel(xlabel, fontsize=10)
        ax_bot.set_ylabel('Learned Mean Gate Weight $g$', fontsize=10)
        ax_bot.set_ylim(0.0, 1.0)
        ax_bot.grid(True, linestyle='--', alpha=0.35)

    plt.tight_layout()
    fig_path = Path(output_dir) / 'fig_exp8_gate_sensitivity_val.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig_path


def run_exp8(
    output_dir='outputs/exp8_gate_sensitivity',
    excel_path='data/dataset.xlsx',
    split_dir='',
    epochs=200,
    seeds=(42,),
    device=None,
    profile_only=False,
    skip_existing=True,
    save_checkpoints=False,
):
    data_cache = None if profile_only else SplitDataCache(excel_path=excel_path, split_dir=split_dir)
    rows = []
    for spec in EXP8_CONFIGS:
        for seed in seeds:
            run_spec = spec.copy()
            run_spec['epochs'] = epochs
            run_spec['seed'] = seed
            rec = run_single_experiment(
                run_spec,
                output_dir=output_dir,
                data_cache=data_cache,
                device=device,
                profile_only=profile_only,
                skip_existing=skip_existing,
                save_checkpoint=save_checkpoints,
            )
            rows.append(rec)
            save_summary_tables(rows, output_dir, 'summary_exp8_gate_sensitivity')
    save_summary_tables(rows, output_dir, 'summary_exp8_gate_sensitivity')
    plot_exp8_results(rows, output_dir)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='outputs/exp8_gate_sensitivity')
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', type=parse_int_list, default=[42])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--profile_only', action='store_true')
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--save_checkpoints', action='store_true')
    args = parser.parse_args()
    run_exp8(
        output_dir=args.output_dir,
        excel_path=args.excel_path,
        split_dir=args.split_dir,
        epochs=args.epochs,
        seeds=args.seeds,
        device=args.device,
        profile_only=args.profile_only,
        skip_existing=not args.no_skip_existing,
        save_checkpoints=args.save_checkpoints,
    )


if __name__ == '__main__':
    main()
