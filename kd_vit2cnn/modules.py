import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureProjector(nn.Module):
    """
    To align CNN feature map to ViT token spacve.
    CNN feature: (B, C, H, W) -> ViT feature (B, N, D)
    """
    def __init__(
            self,
            in_channels,
            out_channels,
            target_spatial_size,
            resize_mode="bilinear",
            use_layernorm=True,
            use_pos_embed=False
        ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.target_spatial_size = target_spatial_size
        self.resize_mode = resize_mode
        self.use_layernorm = use_layernorm
        self.use_pos_embed = use_pos_embed

        if use_layernorm:
            self.ln = nn.LayerNorm(out_channels)
        if use_pos_embed:
            num_tokens = target_spatial_size[0] * target_spatial_size[1]
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, out_channels))
            nn.init.trunc_normal_(self.pos_embed, std=0.2)

    def forward(self, cnn_features):
        # Channel projection: (B, C, H, W) -> (B, D, H, W)
        projected_features = self.conv(cnn_features)

        # Spatial down/up-sampling
        # Size the spatial dimension (H, W)
        if self.resize_mode == "avg":
            resized_features = F.adaptive_avg_pool2d(projected_features, self.target_spatial_size)
        elif self.resize_mode == "max":
            resized_features = F.adaptive_max_pool2d(projected_features, self.target_spatial_size)
        else:
            resized_features = F.interpolate(
                projected_features,
                size=self.target_spatial_size,
                mode=self.resize_mode,
                align_corners=False)

        # Flatten to token sequence: (B, D, H, W) -> (B, D, N) -> (B, N, D)
        token_features = resized_features.flatten(2).transpose(1, 2)

        # Optional normalization
        if self.use_layernorm:
            token_features = self.ln(token_features)
        if self.use_pos_embed:
            token_features = token_features + self.pos_embed
        return token_features

class CNNWithFeatureProjector(nn.Module):
    """
    Connect the CNN with the FeatureProjector.
    """
    def __init__(
            self,
            cnn_backbone,
            in_channels,
            out_channels,
            target_spatial_size,
            resize_mode="bilinear",
            use_layernorm=True,
            use_pos_embed=False
        ):
        super().__init__()
        self.backbone = cnn_backbone
        self.projector = FeatureProjector(
            in_channels,
            out_channels,
            target_spatial_size,
            resize_mode,
            use_layernorm,
            use_pos_embed
            )

    def forward(self, inputs, ):
        feature_map = self.backbone(inputs)
        projected = self.projector(feature_map)
        return projected

    @property
    def device(self):
        return next(self.parameters()).device