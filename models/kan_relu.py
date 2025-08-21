import torch
import torch.nn as nn
import numpy as np


class ReLUKANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        k: int = 3,
        g: int = 5,
    ):
        super(ReLUKANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.g = g

        phase_low = np.arange(-k, g) / g
        phase_height = phase_low + (k + 1) / g
        self.phase_low = nn.Parameter(
            torch.Tensor(np.array([phase_low for i in range(in_dim)])),
            requires_grad=True,
        )
        self.phase_height = nn.Parameter(
            torch.Tensor(np.array([phase_height for i in range(in_dim)])),
            requires_grad=True,
        )

        self.r = 4 * g * g / ((k + 1) * (k + 1))

        self.equal_size_conv = nn.Conv2d(1, out_dim, (g + k, in_dim))

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]

        x = x.view(batch_size, self.in_dim, 1)
        e = self.phase_low.expand(batch_size, -1, -1)
        s = self.phase_height.expand(batch_size, -1, -1)

        x1 = torch.relu(x - e)
        x2 = torch.relu(s - x)
        x = x1 * x2 * self.r
        x = x * x

        x = x.reshape((len(x), 1, self.g + self.k, self.in_dim))
        x = self.equal_size_conv(x)
        x = x.view(batch_size, self.out_dim)
        return x
