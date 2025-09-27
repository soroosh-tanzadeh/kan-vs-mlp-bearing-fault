import torch
import torch.nn.functional as F
import warnings
import math


class Conv1d(torch.nn.Module):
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
    ):
        """
        1D Convolutional layer implemented manually without F.conv1d for fair performance comparison.
        A drop-in replacement for torch.nn.Conv1d.

        Args:
            in_channels (int): Number of channels in the input sequence.
            out_channels (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolving kernel. Default: 3
            stride (int): Stride of the convolution. Default: 1
            padding (int or str): Padding added to both sides of the input. Default: 0
            dilation (int): Spacing between kernel elements. Default: 1
            groups (int): Number of blocked connections from input channels to output channels. Default: 1
            padding_mode (str): Padding mode. Default: 'zeros'
            bias (bool): If True, adds a learnable bias to the output. Default: True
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

        # Validate groups
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("in_channels and out_channels must be divisible by groups")

        self._in_channels_per_group = in_channels // groups
        self._out_channels_per_group = out_channels // groups
        self._in_dim = self._in_channels_per_group * self.kernel_size

        if isinstance(padding, str):
            if padding == "same":
                self.padding = self._calculate_same_padding()
            elif padding == "valid":
                self.padding = 0
            else:
                raise ValueError(f"Invalid padding mode: {padding}")
        else:
            self.padding = padding

        self._reversed_padding_repeated_twice = (self.padding, self.padding)

        # Initialize weight (kernel)
        self.weight = torch.nn.Parameter(
            torch.empty(out_channels, self._in_channels_per_group, kernel_size)
        )
        fan_in = self._in_channels_per_group * kernel_size
        a = math.sqrt(5)  # For compatibility with torch.nn.Conv1d initialization
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        torch.nn.init.uniform_(self.weight, -bound, bound)

        # Initialize bias
        self.bias = None
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_channels))
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Validate input shape
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input tensor (batch, channels, length), got {x.shape}"
            )

        # Apply padding if needed
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = 0
        else:
            padding = self.padding

        # Calculate output length
        input_length = x.shape[2]
        output_length = (
            input_length + 2 * padding - self.dilation * (self.kernel_size - 1) - 1
        ) // self.stride + 1
        if output_length <= 0:
            raise ValueError(
                "Output length is non-positive. Check input size, kernel_size, stride, and dilation."
            )

        # Unfold input
        x_unf = F.unfold(
            x.unsqueeze(-1),
            kernel_size=(self.kernel_size, 1),
            padding=(padding, 0),
            stride=(self.stride, 1),
            dilation=(self.dilation, 1),
        ).squeeze(
            -1
        )  # [B, in_channels * kernel_size, output_length]

        # Reshape for grouped convolution
        batch_size = x.shape[0]
        x_unf = x_unf.permute(0, 2, 1)  # [B, output_length, in_channels * kernel_size]
        x_unf = x_unf.view(
            batch_size, output_length, self.groups, self._in_dim
        )  # [B, output_length, groups, in_channels_per_group * kernel_size]

        # Prepare outputs
        outputs = []
        out_channels_per_group = self._out_channels_per_group
        for g in range(self.groups):
            x_group = x_unf[
                :, :, g, :
            ]  # [B, output_length, in_channels_per_group * kernel_size]
            weight_group = self.weight[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].view(
                out_channels_per_group, self._in_dim
            )  # [out_channels_per_group, in_channels_per_group * kernel_size]
            out_group = torch.matmul(
                x_group, weight_group.T
            )  # [B, output_length, out_channels_per_group]
            outputs.append(out_group)

        # Concatenate group outputs
        output = torch.cat(outputs, dim=2)  # [B, output_length, out_channels]

        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.view(1, 1, -1)

        # Permute to standard shape [B, out_channels, output_length]
        output = output.permute(0, 2, 1)

        return output

    def _calculate_same_padding(self):
        return self.dilation * (self.kernel_size) // 2


if __name__ == "__main__":
    # Example usage
    conv = Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding="same")
    input_tensor = torch.randn(
        32, 1, 2048
    )  # Batch size of 5, 1 channel, sequence length of 8
    output_tensor = torch.nn.MaxPool1d(2)(conv(input_tensor))
    print(output_tensor.shape)  # Should print the shape of the output tensor
