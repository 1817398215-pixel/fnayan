import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from base_components import Transformer
from suppl_trainer import SplitDataCache, save_summary_tables
from train_seq_fusion import set_seed
from training_utils import regression_metrics


class CNN1DRegressor(nn.Module):
    def __init__(self, in_len=408):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x_leaf, x_soil):
        x = torch.cat([x_leaf, x_soil], dim=1).unsqueeze(1)
        return self.head(self.features(x))


class LSTMRegressor(nn.Module):
    def __init__(self, hidden=64, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_leaf, x_soil):
        x = torch.stack([x_leaf, x_soil], dim=-1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class DilatedResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation, dropout=0.2):
        super().__init__()
        pad = dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.shortcut(x)


class TFCNNRegressor(nn.Module):
    def __init__(self, channels=32, dropout=0.2):
        super().__init__()
        self.blocks = nn.Sequential(
            DilatedResBlock(2, channels, dilation=1, dropout=dropout),
            DilatedResBlock(channels, channels, dilation=2, dropout=dropout),
            DilatedResBlock(channels, channels, dilation=4, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(channels, 1)

    def forward(self, x_leaf, x_soil):
        x = torch.stack([x_leaf, x_soil], dim=1)
        return self.head(self.pool(self.blocks(x)).squeeze(-1))


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch),
        ) if stride != 1 or in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class ResNet1DRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, 32, kernel_size=3, padding=1, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        self.layer1 = ResBlock1D(32, 32, stride=1)
        self.layer2 = ResBlock1D(32, 64, stride=2)
        self.layer3 = ResBlock1D(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, 1)

    def forward(self, x_leaf, x_soil):
        x = torch.stack([x_leaf, x_soil], dim=1)
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.head(self.pool(x).squeeze(-1))


class KGFTRegressor(nn.Module):
    def __init__(self, spectral_dim=204, d_model=256, heads=4, depth=6, dropout=0.35, group_size=12):
        super().__init__()
        self.group_size = group_size
        self.n_groups = (spectral_dim + group_size - 1) // group_size
        self.leaf_tokenizer = nn.Linear(group_size, d_model)
        self.soil_tokenizer = nn.Linear(group_size, d_model)
        self.modality_embed = nn.Parameter(torch.randn(1, 2, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, 2 * self.n_groups + 1, d_model))
        self.encoder = Transformer(dim=d_model, depth=depth, heads=heads, dim_head=d_model // heads, mlp_head=d_model * 2, dropout=dropout, mode='ViT')
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def _pad_and_group(self, x):
        B, L = x.shape
        pad = self.n_groups * self.group_size - L
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad), value=0.0)
        return x.reshape(B, self.n_groups, self.group_size)

    def forward(self, x_leaf, x_soil):
        B = x_leaf.shape[0]
        l_tok = self.leaf_tokenizer(self._pad_and_group(x_leaf)) + self.modality_embed[:, 0:1, :]
        s_tok = self.soil_tokenizer(self._pad_and_group(x_soil)) + self.modality_embed[:, 1:2, :]
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), l_tok, s_tok], dim=1) + self.pos_embed
        out = self.norm(self.encoder(tokens)[:, 0])
        return self.head(out)


class SpectralFormerRegressor(nn.Module):
    def __init__(self, spectral_dim=408, d_model=256, heads=4, depth=6, dropout=0.35, band_patch=4):
        super().__init__()
        self.band_patch = band_patch
        self.n_tokens = (spectral_dim + band_patch - 1) // band_patch
        self.gse = nn.Linear(band_patch, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens + 1, d_model))
        self.encoder = Transformer(dim=d_model, depth=depth, heads=heads, dim_head=d_model // heads, mlp_head=d_model * 2, dropout=dropout, mode='CAF')
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x_leaf, x_soil):
        x = torch.cat([x_leaf, x_soil], dim=1)
        B, L = x.shape
        pad = self.n_tokens * self.band_patch - L
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad), value=0.0)
        tokens = self.gse(x.reshape(B, self.n_tokens, self.band_patch))
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), tokens], dim=1) + self.pos_embed
        out = self.norm(self.encoder(tokens)[:, 0])
        return self.head(out)


DL_BASELINES = [
    ('1D-CNN', lambda: CNN1DRegressor(), 1e-3),
    ('LSTM', lambda: LSTMRegressor(), 5e-4),
    ('TFCNN', lambda: TFCNNRegressor(), 5e-4),
    ('KGFT', lambda: KGFTRegressor(d_model=256, heads=4, depth=6, dropout=0.35), 5e-4),
    ('1D-ResNet', lambda: ResNet1DRegressor(), 1e-4),
    ('SpectralFormer', lambda: SpectralFormerRegressor(d_model=256, heads=4, depth=6, dropout=0.35), 5e-4),
]


def train_and_eval_dl(model_fn, lr, train_loader, val_loader, test_loader, scaler_y, device, epochs=150, patience=20, seed=42):
    set_seed(seed)
    model = model_fn().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = float('inf')
    best_state = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        for xl, xs, yb in train_loader:
            xl, xs, yb = xl.to(device), xs.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xl, xs), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xl, xs, yb in val_loader:
                xl, xs, yb = xl.to(device), xs.to(device), yb.to(device)
                val_loss += criterion(model(xl, xs), yb).item()
        val_loss /= len(val_loader)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xl, xs, yb in test_loader:
            preds.append(model(xl.to(device), xs.to(device)).cpu().numpy())
            trues.append(yb.numpy())
    y_pred = scaler_y.inverse_transform(np.vstack(preds))
    y_true = scaler_y.inverse_transform(np.vstack(trues))
    return regression_metrics(y_true, y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--excel_path', type=str, default='data/dataset.xlsx')
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='outputs/baselines_dl')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = SplitDataCache(excel_path=args.excel_path, split_dir=args.split_dir, seed=args.seed)
    X_l_tr, X_l_va, X_l_te, X_s_tr, X_s_va, X_s_te, y_tr, y_va, y_te, scaler_y = cache.get_preprocessed(use_sg_filter=True)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_l_tr), torch.FloatTensor(X_s_tr), torch.FloatTensor(y_tr)), batch_size=args.batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_l_va), torch.FloatTensor(X_s_va), torch.FloatTensor(y_va)), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_l_te), torch.FloatTensor(X_s_te), torch.FloatTensor(y_te)), batch_size=args.batch_size, shuffle=False)

    rows = []
    for name, fn, lr in DL_BASELINES:
        r2, rmse, mae, rrmse = train_and_eval_dl(fn, lr, train_loader, val_loader, test_loader, scaler_y, device, epochs=args.epochs, patience=args.patience, seed=args.seed)
        rows.append({'model': name, 'lr': lr, 'r2': float(r2), 'rmse': float(rmse), 'mae': float(mae), 'rrmse_percent': float(rrmse)})

    save_summary_tables(rows, args.output_dir, 'summary_baselines_dl')


if __name__ == '__main__':
    main()
