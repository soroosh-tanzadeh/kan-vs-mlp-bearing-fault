import torch
import torch.nn as nn
from .relu_kan import ReLUKANLayer, ReLUKAN
from kan import KANLayer, KAN


class KANClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        num_classes=10,
        spline_order=2,
        grid_size=5,
        grid_range: list = [-4, 4],
    ):
        super(KANClassifier, self).__init__()
        self.classifier = KAN(
            width=[2048, 128, 64, 32, num_classes],
            grid=grid_size,
            k=spline_order,
            grid_range=grid_range,
            symbolic_enabled=False,
            save_act=False,
            auto_save=False,
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])
        x = self.classifier(x)
        return x


class ReLUKANClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=512,
        num_classes=10,
        spline_order=2,
        grid_size=5,
        grid_range=[-4, 4],
    ):
        super(ReLUKANClassifier, self).__init__()
        width = [2048, 128, 64, 32, num_classes]
        self.layers = []

        for i in range(len(width) - 1):
            self.layers.append(
                ReLUKANLayer(
                    in_dim=width[i],
                    out_dim=width[i + 1],
                    g=grid_size,
                    k=spline_order,
                    grid_range=grid_range,
                ),
            )
            self.layers.append(nn.LayerNorm(width[i + 1]))
        self.layers = nn.ModuleList(self.layers)

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

        for layer in self.layers:
            x = layer(x)

        return x


if __name__ == "__main__":

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_relu_cwru = ReLUKAN(
        width=[2048, 128, 64, 32, 10], grid=5, k=3, grid_range=[-4, 4]
    )
    print(
        f"Number of parameters ReLUKANClassifier: {count_parameters(model_relu_cwru):,}"
    )

    model_relu_pu = ReLUKAN(
        width=[2048, 128, 64, 32, 3], grid=5, k=3, grid_range=[-4, 4]
    )
    print(
        f"Number of parameters ReLUKANClassifier: {count_parameters(model_relu_pu):,}"
    )

    model_cwru = KAN(
        width=[2048, 128, 64, 32, 10],
        grid=5,
        k=3,
        grid_range=[-4, 4],
        symbolic_enabled=False,
        save_act=False,
        auto_save=False,
    )
    model_cwru.speed(True)
    print(f"Number of parameters KANClassifier: {count_parameters(model_cwru):,}")

    model_pu = KAN(
        width=[2048, 128, 64, 32, 3],
        grid=5,
        k=3,
        grid_range=[-4, 4],
        symbolic_enabled=False,
        save_act=False,
        auto_save=False,
    )
    print(f"Number of parameters KANClassifier: {count_parameters(model_pu):,}")
