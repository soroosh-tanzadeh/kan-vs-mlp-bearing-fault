import torch
import torch.nn as nn
import torch
from torch import nn
from tqdm import tqdm
from matplotlib import pyplot as plt


class ReLUKANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        k: int = 3,
        g: int = 5,
        sigma: float = 1.0,
        shift: float = 0.0,
    ):
        super(ReLUKANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.g = int(g * sigma)  # Scale g to maintain basis density
        self.sigma = nn.Parameter(torch.tensor(sigma), requires_grad=False)

        # Initialize phase_low and phase_high using torch
        phase_low_init = torch.arange(-k, self.g, dtype=torch.float32) / g
        phase_high_init = phase_low_init + (k + 1) / g

        phase_high_init = phase_high_init + shift
        phase_low_init = phase_low_init + shift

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

        self.residual_weight = nn.Parameter(
            torch.randn((in_dim, out_dim)), requires_grad=True
        )
        self.residual_coeff = nn.Parameter(torch.randn(out_dim), requires_grad=True)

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

        residual = x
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

        residual = torch.selu(torch.matmul(residual, self.residual_weight))
        residual = residual.view(batch_size, self.out_dim)
        x = x + self.residual_coeff * residual

        return x


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    def f(x):
        return (
            2 * torch.sin(x)
            + torch.sin(2 * x)
            + (2 / 3) * torch.sin(3 * x)
            + (2 / 4) * torch.sin(4 * x)
            + (2 / 5) * torch.sin(5 * x)
            + (2 / 6) * torch.sin(6 * x)
        )

    class TestDataset(torch.utils.data.Dataset):
        def __init__(self, size):
            self.size = size
            self.x = torch.linspace(0, 4 * torch.pi, size).unsqueeze(1) + torch.rand(
                (size, 1)
            )
            self.x = self.x.to(device)
            self.y = f(self.x).to(device)

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

    dataset = TestDataset(10000)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    ### KAN Relu
    reluKan = ReLUKANLayer(1, 1, k=3, g=50, sigma=4.0, shift=0).to(device)
    optimizer_relu = torch.optim.Adam(reluKan.parameters(), lr=0.001)
    criterion_relu = nn.MSELoss()

    mlp = nn.Sequential(
        nn.Linear(1, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    ).to(device)
    optimizer_mlp = torch.optim.Adam(mlp.parameters(), lr=0.001)
    criterion_mlp = nn.MSELoss()

    epochs = 10

    plt.ion()  # Enable interactive mode
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Curve Fitting - Epoch 0")
    ax.grid(True)

    # Initialize test set for visualization
    X = torch.linspace(0, 4 * torch.pi, 100).to(device).unsqueeze(1)
    Y = f(X).squeeze(1).cpu().numpy()  # True function values
    x_vals = X.squeeze(1).cpu().numpy()

    # Training loops with interactive plotting
    print("Training kan")
    for e in range(epochs):
        # Train ReLU KAN
        print(f"Training relu kan - Epoch {e+1}")
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer_relu.zero_grad()
            y_pred = reluKan(x)
            loss = criterion_relu(y_pred, y)
            loss.backward()
            optimizer_relu.step()
            average_loss += loss.item()
        average_loss /= len(dataloader)
        print(f"Epoch {e+1}, ReLU KAN Loss: {average_loss}")

        # Evaluate and store predictions
        reluKan.eval()
        with torch.no_grad():
            y_pred_relu = reluKan(X).squeeze(1).detach().cpu().numpy()
        reluKan.train()

        # Train MLP
        print(f"Training mlp - Epoch {e+1}")
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer_mlp.zero_grad()
            y_pred = mlp(x)
            loss = criterion_mlp(y_pred, y)
            loss.backward()
            optimizer_mlp.step()
            average_loss += loss.item()
        average_loss /= len(dataloader)
        print(f"Epoch {e+1}, MLP Loss: {average_loss}")

        # Evaluate and store predictions
        mlp.eval()
        with torch.no_grad():
            y_pred_mlp = mlp(X).squeeze(1).detach().cpu().numpy()
        mlp.train()

        # Update plot
        ax.clear()
        ax.plot(x_vals, Y, label="True", color="#1f77b4", linewidth=2)
        ax.plot(x_vals, y_pred_relu, label="ReLU KAN", color="#d62728", linewidth=2)
        ax.plot(x_vals, y_pred_mlp, label="MLP", color="#9467bd", linewidth=2)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title(f"Curve Fitting - Epoch {e+1}")
        ax.grid(True)
        ax.legend()
        plt.draw()
        plt.pause(0.1)  # Brief pause to allow plot update

    reluKan.eval()
    print("Training complete")
    print(reluKan.residual_coeff, reluKan.residual_weight)

    # Keep the final plot displayed
    plt.ioff()
    plt.show()
