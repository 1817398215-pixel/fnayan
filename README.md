# DCAS-Net: Dual-Branch Context-Aware Spectral Fusion Network

Official PyTorch implementation and experimental configurations for:
**Dual-Source Hyperspectral Estimation of Maize Relative Leaf Chlorophyll Content (SPAD) Using a Dual-Branch Transformer with Cross-Layer Context Fusion and Gated Weighted Fusion**.

## Repository Structure

- `base_components.py`: Pre-Norm Transformer blocks with Cross-Layer Context Fusion (CAF) and alternative skip-layer strategies.
- `spectral_sequence_models.py`: `SpectralSeqBackbone`, `GatedWeightedFusion`, and `DCASNet`.
- `models.py`: Unified model exports.
- `training_utils.py`: Regression metrics, training/validation/test loops, gating statistics, and scatter plotting.
- `train_seq_fusion.py`: Unified training/evaluation script for Main Plant-Level Split, 3-Seed LOSO, and 5-Fold Cross-Plot protocols.
- `main.py`: Entry point for main training, module/modality ablations, capacity-matched controls, LOSO, and cross-plot experiments.
- `suppl_trainer.py`: Unified runner and computational profiler (Params, FLOPs, Model Size, Latency, Train Time).
- `run_exp7_caf_comparison.py`: CAF vs. alternative skip-layer strategies (Table 8).
- `run_exp8_gate_sensitivity.py`: Validation-set sensitivity analysis of gating priors (Table 9).
- `run_exp9_ablation_cost.py`: Leave-one-out ablations, capacity-matched controls, and progressive module addition S0–S5 (Tables 7 and 10).
- `run_baselines_ml.py`: Traditional machine learning baselines: PLSR, SVR, RF, XGBoost (Table 5).
- `run_baselines_dl.py`: Deep learning baselines: 1D-CNN, LSTM, TFCNN, KGFT, 1D-ResNet, SpectralFormer (Table 6 and Table A2).
- `configs/experimental_configs.json`: Complete experimental configurations reported in the manuscript.

## Installation

```bash
pip install -r requirements.txt
```

## Expected Input Data Format

Place the paired leaf–soil hyperspectral table at `data/dataset.xlsx` (or pass `--excel_path <path>`):
- Column `0`: Composite sample ID (`<stage>_<plant_id>`, e.g., `1_15`).
- Column `1`: Target RLCC on the `10×SPAD` scale.
- Columns `2:206`: Leaf hyperspectral reflectance (204 bands, 400–1000 nm).
- Column `206`: Paired sample ID check column.
- Columns `207:411`: Root-zone soil hyperspectral reflectance (204 bands, 400–1000 nm).

## Usage

```bash
python train_seq_fusion.py --protocol main --excel_path data/dataset.xlsx
python train_seq_fusion.py --protocol loso --excel_path data/dataset.xlsx
python train_seq_fusion.py --protocol cross_plot --excel_path data/dataset.xlsx
python run_exp7_caf_comparison.py --excel_path data/dataset.xlsx
python run_exp8_gate_sensitivity.py --excel_path data/dataset.xlsx
python run_exp9_ablation_cost.py --excel_path data/dataset.xlsx
python run_baselines_ml.py --excel_path data/dataset.xlsx
python run_baselines_dl.py --excel_path data/dataset.xlsx
```

## Data Availability

The raw hyperspectral dataset and sample-level data tables are not publicly released in this repository due to ongoing multi-season research within the research group, and are available from the corresponding author upon reasonable request.
