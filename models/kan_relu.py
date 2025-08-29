import torch
import torch.nn as nn
import numpy as np


class ReLUKANLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int = 3, g: int = 5):
        super(ReLUKANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.g = g

        phase_low = np.arange(-k, g) / g  # range [-k/g, (g-1)/g]
        phase_high = phase_low + (k + 1) / g  # range [1/g, (g+k)/g]

        self.phase_low = nn.Parameter(
            torch.Tensor(np.array([phase_low for i in range(in_dim)])),
            requires_grad=True,
        )
        self.phase_high = nn.Parameter(
            torch.Tensor(np.array([phase_high for i in range(in_dim)])),
            requires_grad=True,
        )

        self.r = 4 * g * g / ((k + 1) * (k + 1))

        self.coefficient = nn.Parameter(
            torch.Tensor(np.random.rand(g + k, in_dim)), requires_grad=True
        )

        self.equal_size_conv = nn.Conv2d(1, out_dim, (g + k, in_dim))

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]

        x = x.view(batch_size, self.in_dim, 1)
        e = self.phase_low.expand(batch_size, -1, -1)
        s = self.phase_high.expand(batch_size, -1, -1)

        x1 = torch.relu(x - e)
        x2 = torch.relu(s - x)
        x = x1 * x2 * self.r
        x = x * x

        x = x * self.coefficient.T

        x = x.reshape((len(x), 1, self.g + self.k, self.in_dim))
        x = self.equal_size_conv(x)
        x = x.view(batch_size, self.out_dim)
        return x
