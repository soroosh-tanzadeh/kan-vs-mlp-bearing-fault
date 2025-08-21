import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, embedding_dim, dropout, bias):
        super().__init__()
        self.q = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.k = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.v = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        query = self.q(x)
        key = self.k(x)
        value = self.v(x)

        attention_scores = torch.matmul(query, key.transpose(-2, -1))
        attention_scores = attention_scores / (key.size(-1) ** 0.5)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context = torch.matmul(attention_probs, value)
        return context, attention_probs
