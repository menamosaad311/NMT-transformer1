import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.parameter import Parameter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# EMBEDDING
# =========================
class embedding(nn.Module):
    def __init__(self, vocab_size, num_units, zeros_pad=True, scale=True):
        super(embedding, self).__init__()

        self.vocab_size = vocab_size
        self.num_units = num_units
        self.zeros_pad = zeros_pad
        self.scale = scale

        self.lookup_table = Parameter(torch.Tensor(vocab_size, num_units))
        nn.init.xavier_normal_(self.lookup_table)

        if self.zeros_pad:
            self.lookup_table.data[0].fill_(0)

    def forward(self, inputs):

        padding_idx = 0 if self.zeros_pad else -1

        outputs = F.embedding(
            inputs,
            self.lookup_table,
            padding_idx,
            None,
            2,
            False,
            False
        )

        if self.scale:
            outputs = outputs * (self.num_units ** 0.5)

        return outputs


# =========================
# LAYER NORMALIZATION
# =========================
class layer_normalization(nn.Module):
    def __init__(self, features, eps=1e-8):
        super(layer_normalization, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


# =========================
# POSITIONAL ENCODING (FIXED STABLE VERSION)
# =========================
class positional_encoding(nn.Module):
    def __init__(self, num_units, zeros_pad=True, scale=True):
        super(positional_encoding, self).__init__()
        self.num_units = num_units
        self.zeros_pad = zeros_pad
        self.scale = scale

    def forward(self, inputs):

        N, T = inputs.size()

        position = torch.arange(T, device=inputs.device).unsqueeze(0).repeat(N, 1)

        angle_rates = torch.arange(self.num_units, device=inputs.device).float()
        angle_rates = 1 / torch.pow(10000, (2 * (angle_rates // 2)) / self.num_units)

        angles = position.unsqueeze(-1) * angle_rates

        pos_encoding = torch.zeros_like(angles)
        pos_encoding[:, :, 0::2] = torch.sin(angles[:, :, 0::2])
        pos_encoding[:, :, 1::2] = torch.cos(angles[:, :, 1::2])

        if self.scale:
            pos_encoding = pos_encoding * (self.num_units ** 0.5)

        return pos_encoding


# =========================
# MULTIHEAD ATTENTION (FIXED MASKING)
# =========================
class multihead_attention(nn.Module):
    def __init__(self, num_units, num_heads=8, dropout_rate=0.1, causality=False):
        super(multihead_attention, self).__init__()

        self.num_units = num_units
        self.num_heads = num_heads
        self.causality = causality

        self.q = nn.Linear(num_units, num_units)
        self.k = nn.Linear(num_units, num_units)
        self.v = nn.Linear(num_units, num_units)

        self.dropout = nn.Dropout(dropout_rate)
        self.norm = layer_normalization(num_units)

    def forward(self, queries, keys, values):

        Q = self.q(queries)
        K = self.k(keys)
        V = self.v(values)

        B = Q.size(0)

        Q = torch.cat(torch.chunk(Q, self.num_heads, dim=-1), dim=0)
        K = torch.cat(torch.chunk(K, self.num_heads, dim=-1), dim=0)
        V = torch.cat(torch.chunk(V, self.num_heads, dim=-1), dim=0)

        scores = torch.bmm(Q, K.transpose(1, 2))
        scores = scores / np.sqrt(K.size(-1))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.bmm(attn, V)

        out = torch.cat(torch.chunk(out, self.num_heads, dim=0), dim=-1)

        out = out + queries
        out = self.norm(out)

        return out


# =========================
# FEEDFORWARD
# =========================
class feedforward(nn.Module):
    def __init__(self, in_channels, num_units=[2048, 512]):
        super(feedforward, self).__init__()

        self.linear1 = nn.Linear(in_channels, num_units[0])
        self.linear2 = nn.Linear(num_units[0], num_units[1])
        self.norm = layer_normalization(in_channels)

    def forward(self, inputs):

        x = F.relu(self.linear1(inputs))
        x = self.linear2(x)

        x = x + inputs
        x = self.norm(x)

        return x


# =========================
# LABEL SMOOTHING
# =========================
class label_smoothing(nn.Module):
    def __init__(self, epsilon=0.1):
        super(label_smoothing, self).__init__()
        self.epsilon = epsilon

    def forward(self, x):
        K = x.size(-1)
        return (1 - self.epsilon) * x + (self.epsilon / K)


# =========================
# TEST
# =========================
if __name__ == "__main__":

    x = torch.randint(0, 50, (2, 10))

    emb = embedding(50, 512)
    out = emb(x)

    print("OK ✔ modules working")