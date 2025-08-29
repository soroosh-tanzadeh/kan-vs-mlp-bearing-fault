import torch
from torch import nn
from kan import KANLayer, KAN
from tqdm import tqdm
from matplotlib import pyplot as plt
from kan_relu import ReLUKANLayer
from sklearn.preprocessing import MinMaxScaler


class LeanKANLayer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        n_mu=3,
        num=5,
        k=3,
        noise_scale=0.5,
        scale_base_mu=0.0,
        scale_base_sigma=1.0,
        scale_sp=1.0,
        base_fun=torch.nn.SiLU(),
        grid_eps=0.02,
        grid_range=[-1, 1],
        sp_trainable=True,
        sb_trainable=True,
        save_plot_data=True,
        device="cpu",
        sparse_init=False,
    ):
        super(LeanKANLayer, self).__init__()
        if input_dim < n_mu:
            raise ValueError(
                "multiplication order can not be more than number total number of nodes"
            )

        self.n_mu = n_mu
        self.n_add = input_dim - n_mu
        self.output_dim = output_dim
        self.input_dim = input_dim

        self.kan_layer = KANLayer(
            input_dim,
            self.output_dim,
            num,
            k,
            noise_scale,
            scale_base_mu,
            scale_base_sigma,
            scale_sp,
            base_fun,
            grid_eps,
            grid_range,
            sp_trainable,
            sb_trainable,
            save_plot_data,
            device,
            sparse_init,
        )

    def forward(self, x):
        _, _, postacts, _ = self.kan_layer(x)

        y_mul = postacts[:, :, self.n_mu :]
        y_add = postacts[:, :, : self.n_mu]

        y_mul = torch.prod(y_mul, dim=2)  # Shape: (batch_size, n_mu)
        y_add = torch.sum(y_add, dim=2)  # Shape: (batch_size, n_add)

        y = y_mul + y_add

        return y


if __name__ == "__main__":

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    scaler = MinMaxScaler(feature_range=(0, 1))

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

            self.x = torch.tensor(scaler.fit_transform(self.x.cpu())).to(device).float()

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

    dataset = TestDataset(20000)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    ## Optimizer
    lean_kan = LeanKANLayer(1, 1, n_mu=1, k=3, num=50, grid_range=[0, 1]).to(device)
    optimizer = torch.optim.Adam(lean_kan.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    kanModel = KAN(width=[1, 1], grid=50, k=3, grid_range=[0, 1], device=device).to(
        device
    )
    optimizer_kan = torch.optim.Adam(kanModel.parameters(), lr=0.001)
    criterion_kan = nn.MSELoss()
    kanModel.speed(True)

    ### KAN Relu
    reluKan = ReLUKANLayer(1, 1, k=3, g=50).to(device)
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

    print("Training kan")
    for e in range(epochs):
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer_kan.zero_grad()
            y_pred = kanModel(x)
            loss = criterion_kan(y_pred, y)
            loss.backward()
            optimizer_kan.step()
            average_loss = average_loss + loss.item()
        average_loss = loss.item() / len(dataloader)
        print(f"Loss: {average_loss}")

    print("Training lean kan")
    for e in range(epochs):
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer.zero_grad()
            y_pred = lean_kan(x)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            average_loss = average_loss + loss.item()
        average_loss = loss.item() / len(dataloader)
        print(f"Loss: {average_loss}")

    print("Training mlp")
    for e in range(epochs):
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer_mlp.zero_grad()
            y_pred = mlp(x)
            loss = criterion_mlp(y_pred, y)
            loss.backward()
            optimizer_mlp.step()
            average_loss = average_loss + loss.item()
        average_loss = loss.item() / len(dataloader)
        print(f"Loss: {average_loss}")

    print("Training relu kan")
    for e in range(epochs):
        average_loss = 0
        for batch in tqdm(dataloader):
            x, y = batch
            optimizer_relu.zero_grad()
            y_pred = reluKan(x)
            loss = criterion_relu(y_pred, y)
            loss.backward()
            optimizer_relu.step()
            average_loss = average_loss + loss.item()
        average_loss = loss.item() / len(dataloader)
        print(f"Loss: {average_loss}")

    kanModel.eval()
    lean_kan.eval()
    reluKan.eval()

    X = torch.linspace(0, 4 * torch.pi, 100)
    Y = f(X)
    X = (
        torch.tensor(scaler.transform(X.cpu().unsqueeze(1)).squeeze(1))
        .to(device)
        .float()
    )
    plt.plot(X.cpu(), Y.cpu(), label="True")

    y_pred = lean_kan(X.unsqueeze(1)).squeeze(1).detach().to("cpu").numpy()
    plt.plot(X.cpu(), y_pred, label="lean_kan")

    y_pred_kan = kanModel(X.unsqueeze(1)).squeeze(1).detach().to("cpu").numpy()
    plt.plot(X.cpu(), y_pred_kan, label="kan")

    y_pred_relu = reluKan(X.unsqueeze(1)).squeeze(1).detach().to("cpu").numpy()
    plt.plot(X.cpu(), y_pred_relu, label="relu_kan")

    y_pred_mlp = mlp(X.unsqueeze(1)).squeeze(1).detach().to("cpu").numpy()
    plt.plot(X.cpu(), y_pred_mlp, label="mlp")

    plt.legend()

    print(reluKan.phase_low)
    print(reluKan.phase_high)

    plt.show()
