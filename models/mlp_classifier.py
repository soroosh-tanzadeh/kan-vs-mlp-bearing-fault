import torch
import torch.nn as nn


class MlpClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=512,
        num_classes=10,
    ):
        super(MlpClassifier, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim_per_channel, hidden_dim), nn.GELU()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x
