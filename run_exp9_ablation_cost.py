import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from suppl_trainer import SplitDataCache, parse_int_list, run_single_experiment, save_summary_tables


EXP9_CONFIGS = [
    {'exp_id': 'exp9_00_full_dcasnet', 'group': 'full', 'label': 'Full DCAS-Net', 'skip_mode': 'caf', 'input_branch': 'both', 'fusion_type': 'gated', 'use_sg_filter': True, 'use_post_fusion_mlp': True, 'use_gate_weight_feature': True, 'gate_leaf_loss_weight': 0.005},
    {'exp_id': 'exp9_01_wo_sg', 'group': 'leave_one_out', 'label': 'SG Filter removed', 'use_sg_filter': False},
    {'exp_id': 'exp9_02_wo_caf', 'group': 'leave_one_out', 'label': 'CAF removed', 'skip_mode': 'vit'},
    {'exp_id': 'exp9_03_wo_gated_fusion', 'group': 'leave_one_out', 'label': 'Gated Fusion removed', 'fusion_type': 'mean', 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_04_wo_post_mlp', 'group': 'leave_one_out', 'label': 'Post-Fusion MLP removed', 'use_post_fusion_mlp': False},
    {'exp_id': 'exp9_05_wo_gate_feat', 'group': 'leave_one_out', 'label': 'Gate-Weight Feature removed', 'use_gate_weight_feature': False},
    {'exp_id': 'exp9_06_leaf_only', 'group': 'branch_ablation', 'label': 'Leaf Only', 'input_branch': 'leaf', 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_07_leaf_plus_leaf', 'group': 'capacity_control', 'label': 'Leaf + Leaf', 'input_branch': 'leaf_leaf'},
    {'exp_id': 'exp9_08_leaf_shuffled_soil', 'group': 'capacity_control', 'label': 'Leaf + Shuffled Soil', 'input_branch': 'leaf_shuffled_soil'},
    {'exp_id': 'exp9_09_soil_only', 'group': 'branch_ablation', 'label': 'Soil Only', 'input_branch': 'soil', 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_s0_vanilla_vit', 'group': 'progressive', 'label': 'S0: Vanilla Dual-ViT', 'skip_mode': 'vit', 'fusion_type': 'mean', 'use_sg_filter': False, 'use_post_fusion_mlp': False, 'use_gate_weight_feature': False, 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_s1_plus_sg', 'group': 'progressive', 'label': 'S1: + SG Filter', 'skip_mode': 'vit', 'fusion_type': 'mean', 'use_sg_filter': True, 'use_post_fusion_mlp': False, 'use_gate_weight_feature': False, 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_s2_plus_caf', 'group': 'progressive', 'label': 'S2: + CAF', 'skip_mode': 'caf', 'fusion_type': 'mean', 'use_sg_filter': True, 'use_post_fusion_mlp': False, 'use_gate_weight_feature': False, 'gate_leaf_loss_weight': 0.0},
    {'exp_id': 'exp9_s3_plus_gated_fusion', 'group': 'progressive', 'label': 'S3: + Gated Fusion', 'skip_mode': 'caf', 'fusion_type': 'gated', 'use_sg_filter': True, 'use_post_fusion_mlp': False, 'use_gate_weight_feature': False, 'gate_leaf_loss_weight': 0.005},
    {'exp_id': 'exp9_s4_plus_post_mlp', 'group': 'progressive', 'label': 'S4: + Post-Fusion MLP', 'skip_mode': 'caf', 'fusion_type': 'gated', 'use_sg_filter': True, 'use_post_fusion_mlp': True, 'use_gate_weight_feature': False, 'gate_leaf_loss_weight': 0.005},
]


def _add_delta_columns(rows):
    full_rows = [r for r in rows if r.get('exp_id') == 'exp9_00_full_dcasnet']
    if not full_rows:
        return rows
    ref = full_rows[0]
    for r in rows:
        r['delta_params_k'] = round((r['n_parameters'] - ref['n_parameters']) / 1e3, 2)
        r['delta_flops_m'] = round((r['flops'] - ref['flops']) / 1e6, 3)
        if ref.get('r2') is not None and r.get('r2') is not None:
            r['delta_r2_vs_full'] = round(float(r['r2']) - float(ref['r2']), 4)
            r['delta_rmse_vs_full'] = round(float(r['rmse']) - float(ref['rmse']), 4)
    return rows


def plot_exp9_results(rows, output_dir):
    ok_rows = [r for r in rows if r.get('status') == 'ok' and 'r2' in r]
    if not ok_rows:
        return None
    by_id = {}
    for r in ok_rows:
        by_id.setdefault(r['exp_id'], []).append(r)

    prog_ids = [
        'exp9_s0_vanilla_vit',
        'exp9_s1_plus_sg',
        'exp9_s2_plus_caf',
        'exp9_s3_plus_gated_fusion',
        'exp9_s4_plus_post_mlp',
        'exp9_00_full_dcasnet',
    ]
    prog_labels, prog_r2, prog_flops, prog_params = [], [], [], []
    for eid in prog_ids:
        if eid in by_id:
            grp = by_id[eid]
            prog_labels.append(grp[0]['label'].replace('Full DCAS-Net', 'S5: Full DCAS-Net'))
            prog_r2.append(np.mean([x['r2'] for x in grp]))
            prog_flops.append(grp[0]['flops_m'])
            prog_params.append(grp[0]['params_m'])

    if not prog_labels:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    x = np.arange(len(prog_labels))
    axes[0].plot(x, prog_r2, 'o-', color='#4C72B0', linewidth=2.2, markersize=7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(prog_labels, rotation=22, ha='right', fontsize=8.5)
    axes[0].set_ylabel(r'Test $R^2$', color='#4C72B0', fontsize=10.5)
    axes[0].grid(True, linestyle='--', alpha=0.35)
    ax_fl = axes[0].twinx()
    ax_fl.bar(x, prog_flops, width=0.38, alpha=0.25, color='#DD8452')
    ax_fl.set_ylabel('FLOPs per Sample (M)', color='#DD8452', fontsize=10.5)

    for i, lb in enumerate(prog_labels):
        is_full = 'Full' in lb
        axes[1].scatter(prog_params[i], prog_r2[i], s=190 if is_full else 75, marker='*' if is_full else 'o', color='#C44E52' if is_full else '#4C72B0', edgecolors='black', zorder=3)
        axes[1].annotate(lb, (prog_params[i], prog_r2[i]), textcoords='offset points', xytext=(5, 3), fontsize=8)
    axes[1].set_xlabel('Trainable Parameters (M)', fontsize=10.5)
    axes[1].set_ylabel(r'Test $R^2$', fontsize=10.5)
    axes[1].grid(True, linestyle='--', alpha=0.35)

    plt.tight_layout()
    fig_path = Path(output_dir) / 'fig_exp9_ablation_cost.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig_path


def run_exp9(
    output_dir='outputs/exp9_ablation_cost',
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
    for spec in EXP9_CONFIGS:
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
            _add_delta_columns(rows)
            save_summary_tables(rows, output_dir, 'summary_exp9_ablation_cost')
    _add_delta_columns(rows)
    save_summary_tables(rows, output_dir, 'summary_exp9_ablation_cost')
    plot_exp9_results(rows, output_dir)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='outputs/exp9_ablation_cost')
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', type=parse_int_list, default=[42])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--profile_only', action='store_true')
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--save_checkpoints', action='store_true')
    args = parser.parse_args()
    run_exp9(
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
