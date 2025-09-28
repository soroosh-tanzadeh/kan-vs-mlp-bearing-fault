import torch.nn as nn
from .kan_conv import ConvKAN1D, ConvReLUKAN1D
from .conv import Conv1d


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
            Conv1d(
                in_channels=num_channels, out_channels=8, kernel_size=13, padding="same"
            ),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            Conv1d(in_channels=8, out_channels=16, kernel_size=9, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (512, 32)
        self.block3 = nn.Sequential(
            Conv1d(in_channels=16, out_channels=32, kernel_size=8, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (256, 64)
        self.block4 = nn.Sequential(
            Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (128, 64)
        self.block5 = nn.Sequential(
            Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding="same"),
            nn.ReLU(),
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


class MlpConvClassifierModelSmall(nn.Module):
    def __init__(self, num_channels, num_classes):
        super().__init__()
        self.block1 = nn.Sequential(
            Conv1d(
                in_channels=num_channels, out_channels=2, kernel_size=7, padding="same"
            ),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(2, 1024)),
            nn.Dropout(0.1),
        )  # (1024, 2)
        self.block2 = nn.Sequential(
            Conv1d(in_channels=2, out_channels=4, kernel_size=5, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(4, 512)),
            nn.Dropout(0.1),
        )  # (512, 4)
        self.block3 = nn.Sequential(
            Conv1d(in_channels=4, out_channels=8, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(8, 256)),
            nn.Dropout(0.1),
        )  # (256, 8)

        self.flattenLayer = nn.Flatten()
        self.dense = nn.Sequential(
            nn.Linear(8 * 256, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flattenLayer(x)
        x = self.dense(x)
        return x


class KANConvClassifierModel(nn.Module):
    def __init__(self, num_channels, num_classes, k=3, grid_size=5, grid_range=[-4, 4]):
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
                in_channels=num_channels,
                out_channels=8,
                kernel_size=13,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(8, 1024)),
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            ConvKAN1D(
                in_channels=8,
                out_channels=16,
                kernel_size=9,
                padding="same",
                k=3,
                grid_size=5,
                grid_range=[-4, 4],
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(16, 512)),
        )  # (512, 32)
        self.block3 = nn.Sequential(
            ConvKAN1D(
                in_channels=16,
                out_channels=32,
                kernel_size=8,
                padding="same",
                k=3,
                grid_size=5,
                grid_range=[-4, 4],
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(32, 256)),
        )  # (256, 64)
        self.block4 = nn.Sequential(
            ConvKAN1D(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding="same",
                k=3,
                grid_size=5,
                grid_range=[-4, 4],
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(64, 128)),
        )  # (128, 64)
        self.block5 = nn.Sequential(
            ConvKAN1D(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding="same",
                k=3,
                grid_size=5,
                grid_range=[-4, 4],
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(128, 64)),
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


class KANConvClassifierModelSmall(nn.Module):
    def __init__(self, num_channels, num_classes, k=3, grid_size=3, grid_range=[-4, 4]):
        super().__init__()
        self.block1 = nn.Sequential(
            ConvKAN1D(
                in_channels=num_channels,
                out_channels=2,
                kernel_size=7,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(2, 1024)),
            nn.Dropout(0.1),
        )  # (1024, 2)
        self.block2 = nn.Sequential(
            ConvKAN1D(
                in_channels=2,
                out_channels=4,
                kernel_size=5,
                padding="same",
                k=k,
                grid_size=grid_size,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(4, 512)),
            nn.Dropout(0.1),
        )  # (512, 4)
        self.block3 = nn.Sequential(
            ConvKAN1D(
                in_channels=4,
                out_channels=8,
                kernel_size=3,
                padding="same",
                k=k,
                grid_size=grid_size,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(8, 256)),
            nn.Dropout(0.1),
        )  # (256, 8)

        self.flattenLayer = nn.Flatten()
        self.dense = nn.Sequential(
            nn.Linear(8 * 256, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flattenLayer(x)
        x = self.dense(x)
        return x


class ReLUKANConvClassifierModel(nn.Module):
    def __init__(self, num_channels, num_classes, k=3, grid_size=5, grid_range=[-4, 4]):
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
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(8, 1024)),
            nn.Dropout(0.1),
        )  # (1024, 8)
        self.block2 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=8,
                out_channels=16,
                kernel_size=9,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(16, 512)),
            nn.Dropout(0.1),
        )  # (512, 16)
        self.block3 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=16,
                out_channels=32,
                kernel_size=8,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(32, 256)),
            nn.Dropout(0.1),
        )  # (256, 32)
        self.block4 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(64, 128)),
            nn.Dropout(0.1),
        )  # (128, 64)
        self.block5 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(128, 64)),
            nn.Dropout(0.1),
        )  # (64, 128)

        self.flattenLayer = nn.Flatten()
        # 64*128
        self.dense = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(64 * 128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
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


class ReLUKANConvClassifierModelSmall(nn.Module):
    def __init__(self, num_channels, num_classes, k=3, grid_size=3, grid_range=[-4, 4]):
        super().__init__()
        self.block1 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=num_channels,
                out_channels=2,
                kernel_size=7,
                padding="same",
                grid_size=grid_size,
                k=k,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(2, 1024)),
            nn.Dropout(0.1),
        )  # (1024, 2)
        self.block2 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=2,
                out_channels=4,
                kernel_size=5,
                padding="same",
                k=k,
                grid_size=grid_size,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(4, 512)),
            nn.Dropout(0.1),
        )  # (512, 4)
        self.block3 = nn.Sequential(
            ConvReLUKAN1D(
                in_channels=4,
                out_channels=8,
                kernel_size=3,
                padding="same",
                k=k,
                grid_size=grid_size,
                grid_range=grid_range,
            ),
            nn.MaxPool1d(2),
            nn.LayerNorm(normalized_shape=(8, 256)),
            nn.Dropout(0.1),
        )  # (256, 8)

        self.flattenLayer = nn.Flatten()
        self.dense = nn.Sequential(
            nn.Linear(8 * 256, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flattenLayer(x)
        x = self.dense(x)
        return x
