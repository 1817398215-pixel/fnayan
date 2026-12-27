import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from suppl_trainer import SplitDataCache, parse_int_list, run_single_experiment, save_summary_tables


EXP7_CONFIGS = [
    {'exp_id': 'exp7_01_vit_residual', 'group': 'skip_comparison', 'label': 'Traditional Residual (ViT)', 'skip_mode': 'vit'},
    {'exp_id': 'exp7_02_skip_add', 'group': 'skip_comparison', 'label': 'Skip-Add (x + x_{l-2})', 'skip_mode': 'skip_add'},
    {'exp_id': 'exp7_03_skip_proj_add', 'group': 'skip_comparison', 'label': 'Projected Skip-Add', 'skip_mode': 'skip_proj_add'},
    {'exp_id': 'exp7_04_skip_gated', 'group': 'skip_comparison', 'label': 'Gated Skip (Highway)', 'skip_mode': 'skip_gated'},
    {'exp_id': 'exp7_05_skip_dense', 'group': 'skip_comparison', 'label': 'Dense Skip-Concat', 'skip_mode': 'skip_dense'},
    {'exp_id': 'exp7_06_caf_proposed', 'group': 'skip_comparison', 'label': 'CAF (Proposed)', 'skip_mode': 'caf'},
]


def plot_exp7_results(rows, output_dir):
    ok_rows = [r for r in rows if r.get('status') == 'ok' and 'r2' in r]
    if not ok_rows:
        return None
    by_id = {}
    for r in ok_rows:
        by_id.setdefault(r['exp_id'], []).append(r)

    labels, r2_means, rmse_means, params_m = [], [], [], []
    for spec in EXP7_CONFIGS:
        eid = spec['exp_id']
        if eid not in by_id:
            continue
        grp = by_id[eid]
        labels.append(spec['label'])
        r2_means.append(np.mean([x['r2'] for x in grp]))
        rmse_means.append(np.mean([x['rmse'] for x in grp]))
        params_m.append(grp[0]['params_m'])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    y_pos = np.arange(len(labels))
    colors = ['#C44E52' if 'CAF' in lb else '#4C72B0' for lb in labels]

    axes[0].barh(y_pos, r2_means, color=colors, edgecolor='black', linewidth=0.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].set_xlabel(r'Test $R^2$', fontsize=11)
    axes[0].set_xlim(max(0.0, min(r2_means) - 0.03), min(1.0, max(r2_means) + 0.025))
    axes[0].grid(axis='x', linestyle='--', alpha=0.4)
    for i, val in enumerate(r2_means):
        axes[0].text(val + 0.002, i, f'{val:.3f}', va='center', fontsize=8.5)

    for i, lb in enumerate(labels):
        marker = '*' if 'CAF' in lb else 'o'
        size = 200 if 'CAF' in lb else 85
        axes[1].scatter(params_m[i], rmse_means[i], s=size, c=colors[i], marker=marker, edgecolors='black', zorder=3)
        axes[1].annotate(lb.replace(' (Proposed)', ''), (params_m[i], rmse_means[i]), textcoords='offset points', xytext=(5, 4), fontsize=8)
    axes[1].set_xlabel('Trainable Parameters (M)', fontsize=11)
    axes[1].set_ylabel('Test RMSE (10×SPAD)', fontsize=11)
    axes[1].grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    fig_path = Path(output_dir) / 'fig_exp7_caf_comparison.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig_path


def run_exp7(
    output_dir='outputs/exp7_caf_comparison',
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
    for spec in EXP7_CONFIGS:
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
            save_summary_tables(rows, output_dir, 'summary_exp7_caf_comparison')
    save_summary_tables(rows, output_dir, 'summary_exp7_caf_comparison')
    plot_exp7_results(rows, output_dir)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='outputs/exp7_caf_comparison')
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', type=parse_int_list, default=[42])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--profile_only', action='store_true')
    parser.add_argument('--no_skip_existing', action='store_true')
    parser.add_argument('--save_checkpoints', action='store_true')
    args = parser.parse_args()
    run_exp7(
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
