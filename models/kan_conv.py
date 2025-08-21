import torch
import torch.nn.functional as F
import warnings

# from kan import KANLayer
from .kan_relu import ReLUKANLayer


class ConvKAN1D(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding=0,
        dilation: int = 1,
        groups: int = 1,
        padding_mode: str = "zeros",
        bias: bool = True,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_activation: torch.nn.Module = torch.nn.SiLU(),
        grid_eps: float = 0.02,
        grid_range: tuple = (-1, 1),
    ):
        """
        1D Convolutional layer with KAN kernels. A drop-in replacement for torch.nn.Conv1d.

        Args:
            in_channels (int): Number of channels in the input sequence.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolving kernel. Default: 3
            stride (int): Stride of the convolution. Default: 1
            padding (int or str): Padding added to both sides of the input. Default: 0
            dilation (int): Spacing between kernel elements. Default: 1
            groups (int): Number of blocked connections from input channels to output channels. Default: 1
            padding_mode (str): Padding mode. Default: 'zeros'
            bias (bool): Added for compatibility with torch.nn.Conv1d and does not affect the layer. Default: True
            grid_size (int): Number of grid points for the spline. Default: 5
            spline_order (int): Order of the spline. Default: 3
            scale_noise (float): Scale of the noise. Default: 0.1
            scale_base (float): Scale of the base. Default: 1.0
            scale_spline (float): Scale of the spline. Default: 1.0
            enable_standalone_scale_spline (bool): Enable standalone scale for the spline. Default: True
            base_activation (torch.nn.Module): Activation function for the base. Default: torch.nn.SiLU
            grid_eps (float): Epsilon for the grid. Default: 0.02
            grid_range (tuple): Range of the grid. Default: (-1, 1).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode

        if isinstance(padding, str):
            if padding == "same":
                self.padding = self._calculate_same_padding()
            elif padding == "valid":
                self.padding = 0
            else:
                raise ValueError(f"Invalid padding mode: {padding}")
        else:
            self.padding = padding

        self._in_dim = in_channels * self.kernel_size
        self._reversed_padding_repeated_twice = (self.padding, self.padding)

        if not bias:
            warnings.warn("Bias is not used in ConvKAN1D layer", UserWarning)

        self.kan_layer = KANLayer(
            in_dim=self._in_dim,
            out_dim=out_channels,
            num=grid_size,
            k=spline_order,
            noise_scale=scale_noise,
            scale_base_mu=scale_base,
            scale_sp=scale_spline,
            base_fun=base_activation,
            grid_eps=grid_eps,
            grid_range=grid_range,
        )

    def forward(self, x):
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = 0
        else:
            padding = self.padding

        x_unf = F.unfold(
            x.unsqueeze(-1),
            kernel_size=(self.kernel_size, 1),
            padding=(padding, 0),
            stride=(self.stride, 1),
            dilation=(self.dilation, 1),
        ).squeeze(-1)

        batch_size, channels_and_elem, n_patches = x_unf.shape

        x_unf = x_unf.permute(0, 2, 1).reshape(
            batch_size * n_patches, channels_and_elem
        )  # [B * seq_len, out_channels]

        output, _, _, _ = self.kan_layer(x_unf)
        output = output.reshape(batch_size, n_patches, -1).permute(0, 2, 1)

        output_length = (
            x.shape[2] + 2 * padding - self.dilation * (self.kernel_size - 1) - 1
        ) // self.stride + 1

        output = output.view(
            x.shape[0],
            self.out_channels,
            output_length,
        )

        return output

    def _calculate_same_padding(self):
        return self.dilation * (self.kernel_size - 1) // 2


class ConvReLUKAN1D(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding=0,
        dilation: int = 1,
        groups: int = 1,
        padding_mode: str = "zeros",
        bias: bool = True,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_activation: torch.nn.Module = torch.nn.SiLU(),
        grid_eps: float = 0.02,
        grid_range: tuple = (-1, 1),
    ):
        """
        1D Convolutional layer with KAN kernels. A drop-in replacement for torch.nn.Conv1d.

        Args:
            in_channels (int): Number of channels in the input sequence.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolving kernel. Default: 3
            stride (int): Stride of the convolution. Default: 1
            padding (int or str): Padding added to both sides of the input. Default: 0
            dilation (int): Spacing between kernel elements. Default: 1
            groups (int): Number of blocked connections from input channels to output channels. Default: 1
            padding_mode (str): Padding mode. Default: 'zeros'
            bias (bool): Added for compatibility with torch.nn.Conv1d and does not affect the layer. Default: True
            grid_size (int): Number of grid points for the spline. Default: 5
            spline_order (int): Order of the spline. Default: 3
            scale_noise (float): Scale of the noise. Default: 0.1
            scale_base (float): Scale of the base. Default: 1.0
            scale_spline (float): Scale of the spline. Default: 1.0
            enable_standalone_scale_spline (bool): Enable standalone scale for the spline. Default: True
            base_activation (torch.nn.Module): Activation function for the base. Default: torch.nn.SiLU
            grid_eps (float): Epsilon for the grid. Default: 0.02
            grid_range (tuple): Range of the grid. Default: (-1, 1).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode

        if isinstance(padding, str):
            if padding == "same":
                self.padding = self._calculate_same_padding()
            elif padding == "valid":
                self.padding = 0
            else:
                raise ValueError(f"Invalid padding mode: {padding}")
        else:
            self.padding = padding

        self._in_dim = in_channels * self.kernel_size
        self._reversed_padding_repeated_twice = (self.padding, self.padding)

        if not bias:
            warnings.warn("Bias is not used in ConvKAN1D layer", UserWarning)

        self.kan_layer = ReLUKANLayer(
            in_dim=self._in_dim,
            out_dim=out_channels,
            k=spline_order,
            g=grid_size,
        )

    def forward(self, x):
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = 0
        else:
            padding = self.padding

        x_unf = F.unfold(
            x.unsqueeze(-1),
            kernel_size=(self.kernel_size, 1),
            padding=(padding, 0),
            stride=(self.stride, 1),
            dilation=(self.dilation, 1),
        ).squeeze(-1)

        batch_size, channels_and_elem, n_patches = x_unf.shape

        x_unf = x_unf.permute(0, 2, 1).reshape(
            batch_size * n_patches, channels_and_elem
        )  # [B * seq_len, out_channels]

        output = self.kan_layer(x_unf)
        output = output.reshape(batch_size, n_patches, -1).permute(0, 2, 1)

        output_length = (
            x.shape[2] + 2 * padding - self.dilation * (self.kernel_size - 1) - 1
        ) // self.stride + 1

        output = output.view(
            x.shape[0],
            self.out_channels,
            output_length,
        )

        return output

    def _calculate_same_padding(self):
        return self.dilation * (self.kernel_size - 1) // 2


if __name__ == "__main__":
    # Example usage
    conv_kan = ConvKAN1D(in_channels=1, out_channels=16, kernel_size=3, padding="same")
    input_tensor = torch.randn(
        5, 1, 8
    )  # Batch size of 10, 1 channel, sequence length of 64
    output_tensor = torch.nn.MaxPool1d(2)(conv_kan(input_tensor))
    print(output_tensor.shape)  # Should print the shape of the output tensor
