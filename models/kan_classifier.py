import torch
import torch.nn as nn
from .relu_kan import ReLUKANLayer
from kan import KANLayer


class KANClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=512,
        num_classes=10,
        spline_order=2,
        grid_size=5,
        grid_range: list = [-9, 11],
    ):
        super(KANClassifier, self).__init__()
        self.encoder = KANLayer(
            in_dim=input_dim_per_channel,
            out_dim=hidden_dim,
            num=grid_size,
            k=spline_order,
            scale_sp=1.0,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=grid_range,
        )

        self.classifier = KANLayer(
            in_dim=hidden_dim,
            out_dim=num_classes,
            num=grid_size,
            k=spline_order,
            scale_sp=1.0,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=grid_range,
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
        x, _, _, _ = self.encoder(x)
        x, _, _, _ = self.classifier(x)
        return x


class ReLUKANClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=512,
        num_classes=10,
        spline_order=2,
        grid_size=5,
        grid_range=[0, 1],
    ):
        super(ReLUKANClassifier, self).__init__()
        self.normalizer0 = nn.LayerNorm(input_dim_per_channel)
        self.encoder = ReLUKANLayer(
            in_dim=input_dim_per_channel,
            out_dim=hidden_dim,
            g=grid_size,
            k=spline_order,
            grid_range=grid_range,
        )

        self.normalizer = nn.LayerNorm(hidden_dim)

        self.classifier = ReLUKANLayer(
            in_dim=hidden_dim,
            out_dim=num_classes,
            g=grid_size,
            k=spline_order,
            grid_range=grid_range,
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

        x = self.encoder(x)
        x = self.normalizer(x)
        x = self.classifier(x)
        return x
