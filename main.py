import subprocess
import sys


BASE_CONFIG = {
    'script': 'train_seq_fusion.py',
    'protocol': 'main',
    'excel_path': 'data/dataset.xlsx',
    'split_dir': '',
    'save_dir': 'outputs',
    'id_col': 0,
    'target_col': 1,
    'leaf_start_col': 2,
    'leaf_end_col': 206,
    'soil_start_col': 207,
    'soil_end_col': 411,
    'sample_id_check_col': 206,
    'group_sep': '_',
    'split_unit': 'plant',
    'test_size': 0.2,
    'val_size': 0.2,
    'seed': 42,
    'mode': 'CAF',
    'input_branch': 'both',
    'epochs': 200,
    'lr': 3e-4,
    'dim': 256,
    'depth': 6,
    'heads': 4,
    'mlp_dim': 512,
    'patch_size': 4,
    'gate_leaf_prior': 0.8,
    'gate_leaf_loss_weight': 0.005,
    'gate_leaf_target': 0.82,
    'dropout': 0.35,
    'batch_size': 32,
    'weight_decay': 1e-3,
    'loss': 'huber',
    'huber_beta': 0.5,
    'patience': 0,
    'min_delta': 1e-5,
    'lr_factor': 0.7,
    'lr_patience': 20,
    'min_lr': 1e-6,
    'grad_clip': 1.0,
    'input_noise_std': 0.005,
    'use_sg_filter': True,
    'sg_window': 11,
    'sg_poly': 2,
    'spectral_norm': 'sample',
    'use_gated_fusion': True,
    'use_post_fusion_mlp': True,
    'use_gate_weight_feature': True,
}


EXPERIMENTS = [
    {'run_name': 'dcas_net_main', 'enabled': True},
    {'run_name': 'ablation_no_sg_filter', 'enabled': False, 'use_sg_filter': False},
    {'run_name': 'ablation_no_caf', 'enabled': False, 'mode': 'ViT'},
    {'run_name': 'ablation_no_gated_fusion', 'enabled': False, 'use_gated_fusion': False, 'gate_leaf_loss_weight': 0.0},
    {'run_name': 'ablation_no_post_fusion_mlp', 'enabled': False, 'use_post_fusion_mlp': False},
    {'run_name': 'ablation_no_gate_weight_feature', 'enabled': False, 'use_gate_weight_feature': False},
    {'run_name': 'ablation_leaf_only', 'enabled': False, 'input_branch': 'leaf', 'gate_leaf_loss_weight': 0.0},
    {'run_name': 'ablation_leaf_plus_leaf', 'enabled': False, 'input_branch': 'leaf_leaf'},
    {'run_name': 'ablation_leaf_shuffled_soil', 'enabled': False, 'input_branch': 'leaf_shuffled_soil'},
    {'run_name': 'ablation_soil_only', 'enabled': False, 'input_branch': 'soil', 'gate_leaf_loss_weight': 0.0},
    {'run_name': 'dcas_net_loso', 'enabled': False, 'protocol': 'loso'},
    {'run_name': 'leaf_only_loso', 'enabled': False, 'protocol': 'loso', 'input_branch': 'leaf', 'gate_leaf_loss_weight': 0.0},
    {'run_name': 'dcas_net_cross_plot', 'enabled': False, 'protocol': 'cross_plot'},
    {'run_name': 'leaf_only_cross_plot', 'enabled': False, 'protocol': 'cross_plot', 'input_branch': 'leaf', 'gate_leaf_loss_weight': 0.0},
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
    for experiment in EXPERIMENTS:
        if not experiment.get('enabled', False):
            continue
        params = BASE_CONFIG.copy()
        params.update(experiment)
        experiments.append(params)

    for params in experiments:
        command = build_command(params)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
