import torch
import torch.nn as nn
from .kan_relu import ReLUKANLayer
from kan import KANLayer


class KANClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=512,
        num_classes=10,
        spline_order=2,
        grid_size=5,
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
            grid_range=[0, 1],
        )

        self.classifier = KANLayer(
            in_dim=hidden_dim,
            out_dim=num_classes,
            num=5,
            k=spline_order,
            scale_sp=1.0,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=[0, 1],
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
        sigma: float = 4.0,
    ):
        super(ReLUKANClassifier, self).__init__()
        self.encoder = ReLUKANLayer(
            in_dim=input_dim_per_channel,
            out_dim=hidden_dim,
            g=grid_size,
            k=spline_order,
            sigma=sigma,
        )

        self.classifier = ReLUKANLayer(
            in_dim=hidden_dim,
            out_dim=num_classes,
            g=grid_size,
            k=spline_order,
            sigma=sigma,
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

        x = self.encoder(x)
        x = self.classifier(x)
        return x
