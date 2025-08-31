import torch
import torch.nn as nn
import numpy as np


class ReLUKANLayer(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, k: int = 3, g: int = 5, sigma: float = 1.0
    ):
        super(ReLUKANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.g = int(g * sigma)  # Scale g to maintain basis density
        self.sigma = nn.Parameter(torch.tensor(sigma), requires_grad=True)

        # Initialize phase_low and phase_high using torch
        phase_low_init = torch.arange(-k, self.g, dtype=torch.float32) / g
        phase_high_init = phase_low_init + (k + 1) / g

        # Create phase_low and phase_high as [in_dim, g + k] tensors
        self.phase_low = nn.Parameter(
            phase_low_init.unsqueeze(0).expand(in_dim, -1),
            requires_grad=True,
        )
        self.phase_high = nn.Parameter(
            phase_high_init.unsqueeze(0).expand(in_dim, -1),
            requires_grad=True,
        )

        # Normalization factor adjusted for sigma
        self.r = 4 * g * g / ((k + 1) * (k + 1) * sigma**2)

        # Coefficient tensor of shape [g + k, in_dim]
        self.coefficient = nn.Parameter(
            torch.randn(self.g + k, in_dim), requires_grad=True
        )

        # Convolution layer adjusted for new g
        self.equal_size_conv = nn.Conv2d(1, out_dim, (self.g + k, in_dim))

        # Store num_basis for forward pass
        self.num_basis = self.g + k

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]

        x = x.view(batch_size, self.in_dim, 1)
        ## I multiply in forward pass, to keep track of gradient
        e = self.phase_low.expand(batch_size, -1, -1) * self.sigma
        s = self.phase_high.expand(batch_size, -1, -1) * self.sigma

        x1 = torch.relu(x - e)
        x2 = torch.relu(s - x)
        x = x1 * x2 * self.r
        x = x * x

        x = x.reshape((len(x), 1, self.g + self.k, self.in_dim))
        x = self.equal_size_conv(x)
        x = x.view(batch_size, self.out_dim)

        return x
