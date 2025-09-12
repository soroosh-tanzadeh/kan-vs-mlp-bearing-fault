import torch
import torch.nn as nn
from torch import nn
from matplotlib import pyplot as plt
import numpy as np


class ReLUKANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        g: int,
        k: int,
        out_dim: int,
        grid_range: list = [0, 1],
        train_grid: bool = True,
        sp_scale_trainable: bool = False,
        residual_scale_trainable: bool = False,
        residual_scale: float = 1.0,
        sp_scale: float = 1.0,
    ):
        super(ReLUKANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.g = g

        h = abs(grid_range[1] - grid_range[0]) / g
        grid_low = torch.arange(*grid_range, h)
        grid_low = extend_grid(grid_low, h, k_extend=k)
        grid_high = grid_low + (k + 1) * h

        self.grid_size = g + 2 * k

        self.grid_low = nn.Parameter(
            grid_low.unsqueeze(0).expand(in_dim, -1), requires_grad=train_grid
        )
        self.grid_high = nn.Parameter(
            grid_high.unsqueeze(0).expand(in_dim, -1), requires_grad=train_grid
        )

        # Normalization factor
        basisLengh = (k + 1) * h
        self.r = nn.Parameter(
            torch.tensor((1 / ((basisLengh / 2) ** 4)), dtype=torch.float64),
            requires_grad=train_grid,
        )

        self.sp_scale = nn.Parameter(
            torch.tensor(sp_scale), requires_grad=sp_scale_trainable
        )

        self.residual_weight = nn.Parameter(
            torch.randn((in_dim, out_dim)), requires_grad=True
        )
        self.residual_scale = nn.Parameter(
            torch.tensor(residual_scale), requires_grad=residual_scale_trainable
        )

        self.base_fun = nn.SiLU()

        self.equal_size_conv = nn.Conv2d(1, out_dim, (self.grid_size, in_dim))

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]
        residual = x
        x = x.view(batch_size, self.in_dim, 1)
        e = self.grid_high.expand(batch_size, -1, -1)
        s = self.grid_low.expand(batch_size, -1, -1)
        x1 = torch.relu(e - x)
        x2 = torch.relu(x - s)
        x = x1 * x2
        x = x * x * self.r
        x = x.reshape((len(x), 1, self.grid_size, self.in_dim))
        x = self.equal_size_conv(x)
        x = x.reshape((batch_size, self.out_dim))

        x = (self.sp_scale * x) + (
            self.residual_scale
            * self.base_fun(torch.matmul(residual, self.residual_weight))
        )

        return x


class ReLUKAN(nn.Module):
    def __init__(self, width, grid, k, grid_range=(0, 1), device="cpu"):
        super().__init__()
        self.width = width
        self.grid = grid
        self.k = k
        self.rk_layers = []
        for i in range(len(width) - 1):
            self.rk_layers.append(
                ReLUKANLayer(
                    in_dim=width[i],
                    g=grid,
                    k=k,
                    out_dim=width[i + 1],
                    grid_range=grid_range,
                ).to(device)
            )
        self.rk_layers = nn.ModuleList(self.rk_layers)

    def forward(self, x):
        for rk_layer in self.rk_layers:
            x = rk_layer(x)
        return x


def extend_grid(grid, h, k_extend=0):
    """
    extend grid
    """
    for i in range(k_extend):
        grid = torch.cat([torch.Tensor([grid[0] - h]), grid])
        grid = torch.cat([grid, torch.Tensor([grid[-1] + h])])

    return grid


def show_base(phase_num, step):
    rk = ReLUKANLayer(1, phase_num, step, 1, grid_range=(0, 1))
    rk.eval()
    x = torch.Tensor([np.arange(-1, 2, 0.01)]).T
    x1 = torch.relu(x - rk.grid_low)
    x2 = torch.relu(rk.grid_high - x)
    y = (x1 * x2 * x1 * x2) * rk.r
    # y2 = x2
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    for i in range(phase_num + step):
        plt.plot(x, y[:, i : i + 1].detach(), color=colors[i])
        # plt.plot(x, y2[:, i : i + 1].detach(), color=colors[i])
    plt.show()


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    is_cuda = torch.cuda.is_available()
    show_base(5, 3)
    rk = ReLUKANLayer(1, 100, 5, 2, grid_range=(0, 1))
    x = torch.Tensor([np.arange(0, 1024) / 1024]).T
    if is_cuda:
        rk.cuda()
        x = x.cuda()
    y = rk(x).detach().cpu()
    plt.show()
