import torch
import torch.nn as nn
from kan import KANLayer


class KANClassifierConv4BlockModel(nn.Module):
    """
    Initialize the KANClassifierConv4BlockModel with convolutional and KAN layers.

    Parameters
    ----------
    input_channel : int
        The number of input channels for the first convolutional layer.
    number_classes : int
        The number of output classes for the classification layer.
    spline_order : int, optional
        The order of the spline used in KANLayer, by default 2.
    grid_size : int, optional
        The grid size for KANLayer, by default 5.

    Defines the following layers:
    - block1, block2, block3, block4: Convolutional blocks with SiLU activation
      and MaxPooling.
    - flattenLayer: Flattens the output of the convolutional blocks.
    - kan_layer (layer1): A KANLayer for classification.
    """

    def __init__(self, num_channels, num_classes, spline_order=2, grid_size=5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(num_channels, 16, 12, padding="same"),
            nn.SiLU(),
            nn.MaxPool1d(2),
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            nn.Conv1d(16, 32, 8, padding="same"), nn.SiLU(), nn.MaxPool1d(2)
        )  # (512, 32)
        self.block3 = nn.Sequential(
            nn.Conv1d(32, 64, 6, padding="same"), nn.SiLU(), nn.MaxPool1d(2)
        )  # (256, 64)
        self.block4 = nn.Sequential(
            nn.Conv1d(64, 128, 3, padding="same"), nn.SiLU(), nn.MaxPool1d(2)
        )  # (128, 128)

        self.flattenLayer = nn.Flatten()
        self.kan_layer = self.layer1 = KANLayer(
            in_dim=128 * 128,
            out_dim=num_classes,
            num=grid_size,
            k=spline_order,
            scale_sp=1.0,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=[-4, 4],
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.flattenLayer(x)

        x, _, _, _ = self.kan_layer(x)

        return x


class KANClassifierConv1BlockModel(nn.Module):
    def __init__(self, num_channels, num_classes, spline_order=2, grid_size=5):
        """
        Initialize the KANClassifierConv5BlockModel.

        Parameters
        ----------
        input_channel : int
            The number of input channels.
        num_classes : int
            The number of classes.
        """
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(num_channels, 7, 3, padding="valid"), nn.SiLU(), nn.MaxPool1d(2)
        )  # (3, 1023)

        self.flattenLayer = nn.Flatten()
        # 64*128
        self.kan_layer = self.layer1 = KANLayer(
            in_dim=7 * 1023,
            out_dim=num_classes,
            num=grid_size,
            k=spline_order,
            scale_sp=1.0,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=[-4, 4],
        )

    def forward(self, x):
        x = self.block1(x)

        x = self.flattenLayer(x)

        x, _, _, _ = self.kan_layer(x)

        return x


class ClassifierConv5BlockModel(nn.Module):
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
            nn.Conv1d(num_channels, 8, 12, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (1024, 16)
        self.block2 = nn.Sequential(
            nn.Conv1d(8, 16, 8, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
        )  # (512, 32)
        self.block3 = nn.Sequential(
            nn.Conv1d(16, 32, 6, padding="same"), nn.ReLU(), nn.MaxPool1d(2)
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
