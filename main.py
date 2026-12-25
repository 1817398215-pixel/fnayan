# main.py
# Entry point for DCAS-Net main training and ablation experiments

import subprocess
import sys


# Configuration aligned with DCAS-Net paper description (Sections 2.1.4, 2.2, 2.3, 2.4, 3.1)
BASE_CONFIG = {
    'script': 'train_seq_fusion.py',
    'protocol': 'main',         # 'main' (64:16:20 plant split), 'loso' (3-seed LOSO), 'cross_plot' (5-fold cross-plot)
    'excel_path': 'final600.xlsx',
    'split_dir': '',            # Empty: split final600.xlsx at individual plant level (64:16:20, seed=42)
    'train_filename': 'train.xlsx',
    'val_filename': 'val.xlsx',
    'test_filename': 'test.xlsx',
    'id_col': 0,
    'target_col': 1,
    'leaf_start_col': 2,
    'leaf_end_col': 206,        # L = 204 leaf spectral bands
    'soil_start_col': 207,
    'soil_end_col': 411,        # L = 204 soil spectral bands
    'sample_id_check_col': 206,
    'group_sep': '_',
    'split_unit': 'plant',      # Section 2.1.4: individual plant as minimum grouping unit across stages
    'test_size': 0.2,
    'val_size': 0.2,
    'seed': 42,
    'mode': 'CAF',              # Section 2.3.2: Cross-Layer Context Fusion
    'input_branch': 'both',
    'epochs': 200,
    'lr': 3e-4,                 # Section 3.1 / Table 3: lr = 3e-4
    'dim': 256,                 # Section 3.1 / Table 3: d = 256
    'depth': 6,                 # Section 3.1 / Table 3: L = 6
    'heads': 4,                 # Section 3.1 / Table 3: h = 4
    'mlp_dim': 512,             # Fig. 9 & Fig. 12: mlp_dim = 512
    'patch_size': 4,            # Eq. (1): p = 4, N = 51 windows (+ [CLS] = 52)
    'gate_leaf_prior': 0.8,     # Section 2.3.3: pi_0 = 0.8
    'gate_leaf_loss_weight': 0.005,  # Eq. (12): lambda_g = 0.005
    'gate_leaf_target': 0.82,   # Eq. (11): tau = 0.82
    'dropout': 0.35,            # Section 3.1 / Table 3: dropout = 0.35
    'batch_size': 32,           # Section 3.1 / Table 3: batch_size = 32
    'weight_decay': 1e-3,
    'loss': 'huber',            # Eq. (12): primary Huber regression loss
    'huber_beta': 0.5,
    'patience': 0,
    'min_delta': 1e-5,
    'lr_factor': 0.7,
    'lr_patience': 20,
    'min_lr': 1e-6,
    'grad_clip': 1.0,
    'input_noise_std': 0.005,   # Section 2.2: zero-mean Gaussian noise sigma = 0.005 (train only)
    'use_group_split': False,
    'use_sg_filter': True,      # Section 2.2: Savitzky-Golay (window=11, poly=2)
    'sg_window': 11,
    'sg_poly': 2,
    'spectral_norm': 'sample',  # Section 2.2: sample-wise z-score (SNV, axis=1) per spectrum
    'use_gated_fusion': True,   # Section 2.3.3: dynamic gated weighted fusion
    'use_post_fusion_mlp': True,      # Section 2.3.4: Post-Fusion MLP
    'use_gate_weight_feature': True,  # Eq. (14): concatenate full gating vector g
}


# 做消融实验时，只需要把想跑的实验 enabled 改成 True。
# 每个实验会覆盖 BASE_CONFIG 里的同名参数，并保存到不同的结果文件。
ABLATION_EXPERIMENTS = [
    {
        'run_name': 'dcas_net_main',
        'enabled': True,
    },
    {
        'run_name': 'ablation_vit_no_caf',
        'enabled': False,
        'mode': 'ViT',
    },
    {
        'run_name': 'ablation_no_sg_filter',
        'enabled': False,
        'use_sg_filter': False,
    },
    {
        'run_name': 'ablation_no_gated_fusion',
        'enabled': False,
        'use_gated_fusion': False,
    },
    {
        'run_name': 'ablation_no_post_fusion_mlp',
        'enabled': False,
        'use_post_fusion_mlp': False,
    },
    {
        'run_name': 'ablation_no_gate_weight_feature',
        'enabled': False,
        'use_gate_weight_feature': False,
    },
    {
        'run_name': 'ablation_leaf_only',
        'enabled': False,
        'input_branch': 'leaf',
    },
    {
        'run_name': 'ablation_soil_only',
        'enabled': False,
        'input_branch': 'soil',
    },
    # Section 3.6.1: Three-seed Leave-One-Growth-Stage-Out (LOSO) validation (G1-G4, seeds 42/2024/2025)
    {
        'run_name': 'dcas_net_loso',
        'enabled': False,
        'protocol': 'loso',
    },
    # Section 3.6.2: Five-fold Cross-Plot Spatial Generalization (D1-D5, seed=42)
    {
        'run_name': 'dcas_net_cross_plot',
        'enabled': False,
        'protocol': 'cross_plot',
    },
]


def build_command(params):
    script_to_run = params.get('script', 'train_seq_fusion.py')
    command = [sys.executable, script_to_run]

    for key, value in params.items():
        if key in {'script', 'enabled'} or value is None:
            continue

        if isinstance(value, bool):
            command.append(f'--{key}' if value else f'--no-{key}')
        else:
            command.extend([f'--{key}', str(value)])

    return command


def main():
    experiments = []
    for experiment in ABLATION_EXPERIMENTS:
        if not experiment.get('enabled', False):
            continue
        params = BASE_CONFIG.copy()
        params.update(experiment)
        experiments.append(params)

    if not experiments:
        print("没有启用任何实验，请在 ABLATION_EXPERIMENTS 中把 enabled 改为 True。")
        return

    for params in experiments:
        print("\n" + "=" * 50)
        print(f"Running with parameters: {params}")
        print("=" * 50)

        command = build_command(params)
        print("Command:", " ".join(command))

        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Training failed with parameters: {params}")
            print(f"Error: {e}")
        except FileNotFoundError:
            print(f"Error: Could not find '{params.get('script', 'train_seq_fusion.py')}'. Make sure it's in the same directory.")
            break


if __name__ == '__main__':
    main()
