import torch
import torch.nn as nn


class MlpClassifier(nn.Module):
    def __init__(
        self,
        input_dim_per_channel=2048,
        hidden_dim=1024,
        num_classes=10,
    ):
        super(MlpClassifier, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim_per_channel, hidden_dim), nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

        x = self.encoder(x)
        x = self.classifier(x)
        return x
