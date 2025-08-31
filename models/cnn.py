import torch.nn as nn
from .kan_conv import ConvKAN1D, ConvReLUKAN1D


class MlpConvClassifierModel(nn.Module):
    def __init__(self, num_channels, num_classes):
        """
        Initialize the KANClassifierConv5BlockModel.

        Parameters
        ----------
        input_channel : int
            The number of input channels.
        number_classes : int
            The number of classes.
        """
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(num_channels, 8, 13, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            nn.Conv1d(8, 16, 9, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (512, 32)
        self.block3 = nn.Sequential(
            nn.Conv1d(16, 32, 7, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (256, 64)
        self.block4 = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (128, 64)
        self.block5 = nn.Sequential(
            nn.Conv1d(64, 128, 3, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (64, 128)

        self.flattenLayer = nn.Flatten()
        # 64*128
        self.dense = nn.Sequential(
            nn.Linear(64 * 128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        x = self.flattenLayer(x)

        x = self.dense(x)

        return x


class KANConvClassifierModel(nn.Module):
    def __init__(self, num_channels, num_classes):
        """
        Initialize the KANClassifierConv5BlockModel.

        Parameters
        ----------
        input_channel : int
            The number of input channels.
        number_classes : int
            The number of classes.
        """
        super().__init__()
        self.block1 = nn.Sequential(
            ConvKAN1D(
                in_channels=num_channels, out_channels=8, kernel_size=13, padding="same"
            ),
            nn.MaxPool1d(2),
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            ConvKAN1D(in_channels=8, out_channels=16, kernel_size=9, padding="same"),
            nn.MaxPool1d(2),
        )  # (512, 32)
        self.block3 = nn.Sequential(
            ConvKAN1D(in_channels=16, out_channels=32, kernel_size=7, padding="same"),
            nn.MaxPool1d(2),
        )  # (256, 64)
        self.block4 = nn.Sequential(
            ConvKAN1D(in_channels=32, out_channels=64, kernel_size=3, padding="same"),
            nn.MaxPool1d(2),
        )  # (128, 64)
        self.block5 = nn.Sequential(
            ConvKAN1D(in_channels=64, out_channels=128, kernel_size=3, padding="same"),
            nn.MaxPool1d(2),
        )  # (64, 128)

        self.flattenLayer = nn.Flatten()
        # 64*128
        self.dense = nn.Sequential(
            nn.Linear(64 * 128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        x = self.flattenLayer(x)

        x = self.dense(x)

        return x


class ReLUKANConvClassifierModel(nn.Module):
    def __init__(
        self,
        num_channels,
        num_classes,
        sigma: float = 4.0,
    ):
        """
        Initialize the KANClassifierConv5BlockModel.

        Parameters
        ----------
        input_channel : int
            The number of input channels.
        number_classes : int
            The number of classes.
        """
        super().__init__()
        self.block1 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=num_channels,
                out_channels=8,
                kernel_size=13,
                padding="same",
                sigma=sigma,
            ),
            nn.MaxPool1d(2),
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=8,
                out_channels=16,
                kernel_size=9,
                padding="same",
                sigma=sigma,
            ),
            nn.MaxPool1d(2),
        )  # (512, 32)
        self.block3 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=16,
                out_channels=32,
                kernel_size=7,
                padding="same",
                sigma=sigma,
            ),
            nn.MaxPool1d(2),
        )  # (256, 64)
        self.block4 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding="same",
                sigma=sigma,
            ),
            nn.MaxPool1d(2),
        )  # (128, 64)
        self.block5 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding="same",
                sigma=sigma,
            ),
            nn.MaxPool1d(2),
        )  # (64, 128)

        self.flattenLayer = nn.Flatten()
        # 64*128
        self.dense = nn.Sequential(
            nn.Linear(64 * 128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        x = self.flattenLayer(x)

        x = self.dense(x)

        return x
