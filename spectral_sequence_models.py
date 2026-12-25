# spectral_sequence_models.py
# Dual-Branch Context-Aware Spectral Fusion Network (DCAS-Net)

import math
import torch
import torch.nn as nn
from base_components import Transformer


class SpectralSeqBackbone(nn.Module):
    """Transformer-based Spectral Sequence Backbone with non-overlapping patch
    embedding, learnable [CLS] token, learnable positional encoding, and CAF.
    """
    def __init__(self, in_len=204, d_model=256, depth=6, heads=4, mlp_dim=512, dropout=0.35, mode='CAF', patch_size=4):
        super().__init__()
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError("patch_size must be >= 1")
        if d_model % heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by heads ({heads})")

        self.in_len = int(in_len)
        self.num_patches = (self.in_len + self.patch_size - 1) // self.patch_size

        # Eq. (1)-(3): Non-overlapping local spectral window linear projection Linear(p, d_model)
        self.band_embedding = nn.Linear(self.patch_size, d_model)

        # Eq. (4)-(5): Modality-specific learnable [CLS] token and positional encoding (N + 1)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, d_model))

        dim_head = d_model // heads
        self.transformer = Transformer(
            dim=d_model,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_head=mlp_dim,
            dropout=dropout,
            num_channel=self.num_patches + 1,
            mode=mode
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x shape: (B, L)
        B, L = x.shape
        if L > self.in_len:
            raise ValueError(f"Input spectral length {L} exceeds configured length {self.in_len}")

        pad_len = self.num_patches * self.patch_size - L
        if pad_len > 0:
            x = torch.nn.functional.pad(x, (0, pad_len), value=0.0)

        # (B, L) -> (B, N, p) -> (B, N, d_model)
        x = x.reshape(B, self.num_patches, self.patch_size)
        x = self.band_embedding(x)

        # Prepend [CLS] token and add positional encoding: (B, N + 1, d_model)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, :(self.num_patches + 1)]

        # Encode through Transformer blocks (CAF or ViT)
        x = self.transformer(x)

        # Extract [CLS] token at position 0 and apply LayerNorm -> (B, d_model)
        cls_output = self.norm(x[:, 0])
        return cls_output


class GatedWeightedFusion(nn.Module):
    """Dynamic Gated Weighted Fusion module.

    Computes feature-level gating vector g = sigmoid(W_g [z_leaf || z_soil] + b_g)
    and complementary weighted fusion f_fused = g * z_leaf + (1 - g) * z_soil.
    """
    def __init__(self, in_dim, leaf_prior=0.8):
        super().__init__()
        leaf_prior = min(max(float(leaf_prior), 0.01), 0.99)
        gate_linear = nn.Linear(in_dim * 2, in_dim)
        # Weight init: N(0, 1e-3); Bias init: logit(pi_0) with default pi_0 = 0.8
        nn.init.normal_(gate_linear.weight, mean=0.0, std=1e-3)
        nn.init.constant_(gate_linear.bias, math.log(leaf_prior / (1.0 - leaf_prior)))
        self.gating_network = nn.Sequential(
            gate_linear,
            nn.Sigmoid()
        )

    def forward(self, f_leaf, f_soil):
        # f_leaf, f_soil shape: (B, d_model)
        x_cat = torch.cat([f_leaf, f_soil], dim=1)
        g = self.gating_network(x_cat)  # (B, d_model) in (0, 1)
        fused_features = g * f_leaf + (1.0 - g) * f_soil
        return fused_features, g


class DCASNet(nn.Module):
    """Dual-Branch Context-Aware Spectral Fusion Network (DCAS-Net).

    Integrates:
    1. Independent leaf and root-zone soil SpectralSeqBackbone encoders with CAF.
    2. Dynamic Gated Weighted Fusion module (GatedWeightedFusion).
    3. State-Aware Gated Linkage Regression Head (Post-Fusion MLP + [f_processed || g] + funnel MLP).
    """
    def __init__(
        self,
        spectral_dim=204,
        d_model=256,
        depth=6,
        heads=4,
        mlp_dim=512,
        dropout=0.35,
        num_classes=1,
        mode='CAF',
        input_branch='both',
        use_gated_fusion=True,
        use_post_fusion_mlp=True,
        use_gate_weight_feature=True,
        patch_size=4,
        gate_leaf_prior=0.8
    ):
        super().__init__()
        if input_branch not in {'both', 'leaf', 'soil'}:
            raise ValueError("input_branch must be one of: 'both', 'leaf', 'soil'")

        self.input_branch = input_branch
        self.use_gated_fusion = use_gated_fusion
        self.use_gate_weight_feature = use_gate_weight_feature

        # Module 1: Independent dual-branch spectral sequence backbones (no shared parameters)
        self.leaf_branch = None
        self.soil_branch = None
        if input_branch in {'both', 'leaf'}:
            self.leaf_branch = SpectralSeqBackbone(
                in_len=spectral_dim, d_model=d_model, depth=depth, heads=heads,
                mlp_dim=mlp_dim, dropout=dropout, mode=mode, patch_size=patch_size
            )
        if input_branch in {'both', 'soil'}:
            self.soil_branch = SpectralSeqBackbone(
                in_len=spectral_dim, d_model=d_model, depth=depth, heads=heads,
                mlp_dim=mlp_dim, dropout=dropout, mode=mode, patch_size=patch_size
            )

        # Module 2: Dynamic gated weighted fusion
        self.fusion_module = (
            GatedWeightedFusion(d_model, leaf_prior=gate_leaf_prior)
            if use_gated_fusion and input_branch == 'both'
            else None
        )

        # Module 3a: Post-Fusion MLP (Eq. 13)
        # LayerNorm -> Linear(d_model, mlp_dim) -> GELU -> Dropout -> Linear(mlp_dim, d_model)
        if use_post_fusion_mlp:
            self.post_fusion_mlp = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, mlp_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_dim, d_model)
            )
        else:
            self.post_fusion_mlp = nn.Identity()

        # Module 3b: State-Aware funnel-shaped regression head (Eq. 14-15)
        # LayerNorm(2*d_model) -> Linear(2*d_model, mlp_dim) -> GELU -> Dropout
        # -> Linear(mlp_dim, d_model) -> GELU -> Dropout -> Linear(d_model, 1)
        regression_input_dim = d_model * 2 if use_gate_weight_feature else d_model
        self.regression_head = nn.Sequential(
            nn.LayerNorm(regression_input_dim),
            nn.Linear(regression_input_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, leaf_spectra, soil_spectra):
        # 1. Dual-branch feature extraction and dynamic gated fusion
        if self.input_branch == 'leaf':
            fused = self.leaf_branch(leaf_spectra)
            g = torch.ones_like(fused)
        elif self.input_branch == 'soil':
            fused = self.soil_branch(soil_spectra)
            g = torch.zeros_like(fused)
        else:
            z_leaf = self.leaf_branch(leaf_spectra)  # (B, d_model)
            z_soil = self.soil_branch(soil_spectra)  # (B, d_model)

            if self.use_gated_fusion:
                fused, g = self.fusion_module(z_leaf, z_soil)
            else:
                fused = 0.5 * (z_leaf + z_soil)
                g = torch.full_like(fused, 0.5)

        # 2. Post-Fusion MLP (Eq. 13)
        fused_processed = self.post_fusion_mlp(fused)  # (B, d_model)

        # 3. Concatenate processed fused representation with full gating vector g (Eq. 14)
        if self.use_gate_weight_feature:
            regression_input = torch.cat([fused_processed, g], dim=1)  # (B, 2 * d_model)
        else:
            regression_input = fused_processed

        # 4. State-aware regression head (Eq. 15)
        output = self.regression_head(regression_input)  # (B, 1)
        return output, g


# Backward-compatible alias
SpectralSeqFusion = DCASNet
