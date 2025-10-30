import torch.nn as nn
import torch.nn.functional as F

class FeatureProjector(nn.Module):
    """
    To align CNN feature map to ViT token spacve.
    CNN feature: (B, C, H, W) -> ViT feature (B, N, D)
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, cnn_features, target_spatial_size):
        # Channel projection: (B, C, H, W) -> (B, D, H, W)
        projected_features = self.conv(cnn_features)

        # Spatial down/up-sampling
        # Size the spatial dimension (H, W)
        resized_features = F.adaptive_avg_pool2d(projected_features, target_spatial_size)

        # Flatten to token sequence: (B, D, H, W) -> (B, D, N) -> (B, N, D)
        token_features = resized_features.flatten(2).transpose(1, 2)
        return token_features

class CNNWithFeatureProjector(nn.Module):
    """
    Connect the CNN with the FeatureProjector.
    """
    def __init__(self, cnn_backbone, in_channels, out_channels, target_spatial_size):
        super().__init__()
        self.backbone = cnn_backbone
        self.projector = FeatureProjector(in_channels, out_channels)
        self.target_spatial_size = target_spatial_size

    def forward(self, inputs, ):
        feature_map = self.backbone(inputs)
        projected = self.projector(feature_map, self.target_spatial_size)
        return projected

    @property
    def device(self):
        return next(self.parameters()).device