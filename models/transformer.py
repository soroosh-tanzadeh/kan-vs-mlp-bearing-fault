import torch
from torch import nn
from .embedding import EmbeddingKAN, EmbeddingMlp, EmbeddingLinear, IdentityEmbedding
from kan import KANLayer, KAN
from .kan_relu import ReLUKANLayer


class TransformerEncoderBlockMLP(nn.Module):
    def __init__(
        self,
        embedding_dim=64,
        with_class_token=True,
        feedforward_dim=256,
        num_heads=8,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.with_class_token = with_class_token

        self.layer_norm0 = nn.LayerNorm(embedding_dim)
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
        )
        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, embedding_dim),
        )

    def forward(self, x):
        x = self.layer_norm0(x)
        x = x + self.attention(x, x, x)[0]

        x = self.layer_norm1(x)

        x_feedforward = self.feedforward(x)
        x = x + x_feedforward

        x = self.layer_norm2(x)
        return x

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


class TransformerEncoderBlockKAN(nn.Module):
    def __init__(
        self,
        embedding_dim=64,
        with_class_token=True,
        feedforward_dim=256,
        grid_size=16,
        spline_order=3,
        spline_scale=1.0,
        base_scale=1.0,
        num_heads=8,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.with_class_token = with_class_token

        self.layer_norm0 = nn.LayerNorm(embedding_dim)
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
        )

        zeroFunction = lambda x: torch.zeros_like(x)

        self.feedforward = KAN(
            width=[embedding_dim, feedforward_dim, feedforward_dim, embedding_dim],
            grid=grid_size,
            k=spline_order,
            scale_base_sigma=base_scale,
            scale_base_mu=base_scale,
            base_fun=torch.nn.SiLU() if base_scale > 0.0 else zeroFunction,
            grid_eps=0.01,
            grid_range=[-1, 1],
        )
        self.feedforward.speed(True)
        if spline_scale == 0.0:
            self.feedforward.coef.requires_grad = False
            self.feedforward.coef.zero_()

    def forward(self, x: torch.Tensor):
        x = self.layer_norm0(x)
        x = x + self.attention(x, x, x)[0]

        x = self.layer_norm1(x)

        x_original_shape = x.shape
        x = x.reshape(x.shape[0] * x.shape[1], -1)

        x_feedforward = self.feedforward.forward(x)
        x = x + x_feedforward

        x = x_feedforward.reshape(x_original_shape[0], x_original_shape[1], -1)

        x = self.layer_norm2(x)
        return x


class TransformerEncoderBlockReLUKAN(nn.Module):
    def __init__(
        self,
        embedding_dim=64,
        with_class_token=True,
        feedforward_dim=256,
        num_heads=8,
        k=3,
        g=5,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.with_class_token = with_class_token

        self.layer_norm0 = nn.LayerNorm(embedding_dim)
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
        )
        self.feedforward = nn.Sequential(
            ReLUKANLayer(embedding_dim, feedforward_dim, k=k, g=g),
            ReLUKANLayer(feedforward_dim, embedding_dim, k=k, g=g),
        )

    def forward(self, x):
        x_original_shape = x.shape

        x = self.layer_norm0(x)
        x = x + self.attention(x, x, x)[0]

        x = self.layer_norm1(x)

        x = x.reshape(x.shape[0] * x.shape[1], -1)

        x_feedforward = self.feedforward(x)
        x = x + x_feedforward

        x = x_feedforward.reshape(x_original_shape[0], x_original_shape[1], -1)

        x = self.layer_norm2(x)
        return x

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


class TransformerEncoderClassifierMLP(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        patch_size=32,
        embedding_dim=64,
        positional_encoding=True,
        with_class_token=True,
        embedding_hidden_dim=128,
        feedforward_dim=256,
        num_heads=8,
        embedder_grid_size=5,
        embedder_spline_order=3,
        num_encoders=12,
        number_of_channels=2,
        num_classes=10,
        dropout_rate=0.1,
        embedding_model="mlp",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.with_class_token = with_class_token

        if embedding_model == "mlp":
            self.embedding = EmbeddingMlp(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
                hidden_dim=embedding_hidden_dim,
            )
        elif embedding_model == "kan":
            self.embedding = EmbeddingKAN(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
                grid_size=embedder_grid_size,
                spline_order=embedder_spline_order,
            )
        elif embedding_model == "linear":
            self.embedding = EmbeddingLinear(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
                number_of_channels=number_of_channels,
            )

        self.dropout = nn.Dropout(dropout_rate)
        self.num_encoders = num_encoders
        for i in range(num_encoders):
            setattr(
                self,
                f"encoder{i}",
                TransformerEncoderBlockMLP(
                    embedding_dim=embedding_dim,
                    with_class_token=with_class_token,
                    feedforward_dim=feedforward_dim,
                    num_heads=num_heads,
                ),
            )

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, num_classes),
        )

    def encode(self, x):
        x = self.embedding(x)
        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        return x

    def forward(self, x):
        x = self.embedding(x)
        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        x = self.classifier(x)
        return x

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


class TransformerEncoderClassifierKAN(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        patch_size=32,
        embedding_dim=64,
        feedforward_dim=128,
        positional_encoding=True,
        with_class_token=True,
        num_classes=10,
        dropout_rate=0.1,
        num_encoders=12,
        num_heads=8,
        encoder_grid_size=5,
        embedding_hidden_dim=0,
        encoder_spline_order=3,
        classifier_grid_size=5,
        spline_scale=1.0,
        base_scale=1.0,
        classifier_spline_order=3,
        embedding_model="kan",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.positional_encoding = positional_encoding
        self.with_class_token = with_class_token
        self.num_encoders = num_encoders

        self.embedding = IdentityEmbedding(
            positional_encoding=positional_encoding,
            input_dim=input_dim,
            patch_size=patch_size,
            with_class_token=with_class_token,
        )
        if embedding_model == "mlp":
            self.embedding = EmbeddingMlp(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
                hidden_dim=embedding_hidden_dim,
            )
        elif embedding_model == "kan":
            self.embedding = EmbeddingKAN(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
            )
        elif embedding_model == "linear":
            self.embedding = EmbeddingLinear(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
            )
        for i in range(num_encoders):
            setattr(
                self,
                f"encoder{i}",
                TransformerEncoderBlockKAN(
                    embedding_dim=embedding_dim,
                    with_class_token=with_class_token,
                    feedforward_dim=feedforward_dim,
                    num_heads=num_heads,
                    grid_size=encoder_grid_size,
                    spline_order=encoder_spline_order,
                    spline_scale=spline_scale,
                    base_scale=base_scale,
                ),
            )

        self.dropout = nn.Dropout(dropout_rate)

        self.classifier = KANLayer(
            in_dim=embedding_dim,
            out_dim=num_classes,
            num=classifier_grid_size,
            k=classifier_spline_order,
            scale_sp=spline_scale,
            scale_base_sigma=base_scale,
            base_fun=torch.nn.SiLU(),
            grid_eps=0.01,
            grid_range=[-10, 10],
        )

    def encode(self, x):
        if self.embedding != None:
            x = self.embedding(x)

        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        return x

    def forward(self, x):
        if self.embedding != None:
            x = self.embedding(x)

        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        x, _, _, _ = self.classifier(x)
        return x

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


class TransformerEncoderClassifierReLUKAN(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        patch_size=32,
        embedding_dim=64,
        feedforward_dim=128,
        positional_encoding=True,
        with_class_token=True,
        num_classes=10,
        dropout_rate=0.1,
        num_encoders=12,
        num_heads=8,
        encoder_grid_size=5,
        embedding_hidden_dim=0,
        encoder_spline_order=3,
        classifier_grid_size=5,
        classifier_spline_order=3,
        embedding_model="kan",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.positional_encoding = positional_encoding
        self.with_class_token = with_class_token
        self.num_encoders = num_encoders

        self.embedding = IdentityEmbedding(
            positional_encoding=positional_encoding,
            input_dim=input_dim,
            patch_size=patch_size,
            with_class_token=with_class_token,
        )
        if embedding_model == "mlp":
            self.embedding = EmbeddingMlp(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
                hidden_dim=embedding_hidden_dim,
            )
        elif embedding_model == "linear":
            self.embedding = EmbeddingLinear(
                positional_encoding=positional_encoding,
                embedding_dim=embedding_dim,
                input_dim=input_dim,
                patch_size=patch_size,
                with_class_token=with_class_token,
            )
        for i in range(num_encoders):
            setattr(
                self,
                f"encoder{i}",
                TransformerEncoderBlockReLUKAN(
                    embedding_dim=embedding_dim,
                    with_class_token=with_class_token,
                    feedforward_dim=feedforward_dim,
                    num_heads=num_heads,
                    g=encoder_grid_size,
                    k=encoder_spline_order,
                ),
            )

        self.dropout = nn.Dropout(dropout_rate)

        self.classifier = ReLUKANLayer(
            in_dim=embedding_dim,
            out_dim=num_classes,
            k=classifier_spline_order,
            g=classifier_grid_size,
        )

    def encode(self, x):
        if self.embedding != None:
            x = self.embedding(x)

        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        return x

    def forward(self, x):
        if self.embedding != None:
            x = self.embedding(x)

        for i in range(self.num_encoders):
            x = getattr(self, f"encoder{i}")(x)
            x = self.dropout(x)

        if self.with_class_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        x = self.classifier(x)
        return x

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


if __name__ == "__main__":
    model = TransformerEncoderClassifierMLP(
        input_dim=2048,
        patch_size=16,
        embedding_dim=64,
        positional_encoding=False,
        num_classes=10,
    )
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(32, 2, 2048)
    y = model(x)
    print(y.shape)
