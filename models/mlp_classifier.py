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
            nn.Linear(input_dim_per_channel, hidden_dim), nn.SiLU()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1024),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

        x = self.encoder(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_cwru = MlpClassifier(2048, 1024, 10)
    model_pu = MlpClassifier(2048, 1024, 3)
    print(f"CWRU parameters: {count_parameters(model_cwru):,}")
    print(f"CWRU parameters: {count_parameters(model_pu):,}")
    