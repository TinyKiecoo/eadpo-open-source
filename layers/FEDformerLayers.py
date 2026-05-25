import numpy as np
import torch
from torch import nn
from .AutoformerLayers import MovingAverage, SeasonalLayerNorm
from .FeedForwardLayers import ConvFeedForward


class FourierBlock(nn.Module):
    def __init__(self, d_model, n_heads, seq_len, modes=64, random=True):
        super(FourierBlock, self).__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        max_modes = seq_len // 2 + 1
        self.modes = min(modes, max_modes)
        self.index = np.random.choice(range(max_modes), self.modes, replace=False) if random else np.arange(self.modes)
        self.scale = 1 / (d_model * d_model)
        self.weights = nn.Parameter(
            self.scale * torch.rand(self.modes, n_heads, d_model // n_heads, d_model // n_heads, dtype=torch.cfloat)
        )  # L H E E
        self.n_heads = n_heads

    def forward(self, x):
        B, L, E = x.shape
        H = self.n_heads
        x = x.view(B, L, H, -1)  # [B, L, H, E]
        x = x.permute(0, 2, 3, 1)  # [B, H, E, L]
        # Compute Fourier coefficients
        x_ft = torch.fft.rfft(x, dim=-1).permute(3, 0, 1, 2)  # [L, B, H, E]
        x_ft = x_ft[self.index, :, :, :]  # [L, B, H, E]
        # Perform Fourier neural operations
        out_ft = torch.einsum("lbhe,lhee->lbhe", x_ft, self.weights)  # [L, B, H, E]
        # Return to time domain
        out_ft = out_ft.permute(1, 2, 3, 0)  # [B, H, E, L]
        x = torch.fft.irfft(out_ft, n=x.size(-1))  # [B, H, E, L]
        x = x.permute(0, 3, 1, 2)  # [B, L, H, E]
        x = x.view(B, L, -1)  # [B, L, H*E]
        return x


class MultiSeasonalTrendDecomp(nn.Module):
    def __init__(self, kernel_sizes: list):
        super(MultiSeasonalTrendDecomp, self).__init__()
        self.moving_avgs = nn.ModuleList([MovingAverage(kernel_size, stride=1) for kernel_size in kernel_sizes])
        self.layer = torch.nn.Linear(1, len(kernel_sizes))

    def forward(self, x):
        # B L E
        moving_means = []
        for moving_avg in self.moving_avgs:
            moving_means.append(moving_avg(x))
        moving_means = torch.stack(moving_means, dim=-1)
        moving_means = torch.sum(moving_means * nn.Softmax(-1)(self.layer(x.unsqueeze(-1))), dim=-1)
        res = x - moving_means
        return res, moving_means


class FEDformerEncoderLayer(nn.Module):

    def __init__(
            self,
            d_model,
            n_heads,
            seq_len,
            kernel_size: list,
            modes=64,
            random=True,
            d_ff=None,
            dropout=0.1,
            activation=nn.GELU()
    ):
        super(FEDformerEncoderLayer, self).__init__()
        if d_ff is None:
            d_ff = d_model * 4
        self.attention = FourierBlock(
            d_model, n_heads, seq_len, modes, random
        )
        self.feed_forward = ConvFeedForward(d_model, d_ff, activation)
        self.decomp = MultiSeasonalTrendDecomp(kernel_size)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x):
        new_x = self.attention(x)
        x = x + self.dropout(new_x)
        x, _ = self.decomp(x)
        y = self.feed_forward(x)
        y = self.dropout(y)
        res, _ = self.decomp(x + y)
        return res


class FEDformerEncoder(nn.Module):

    def __init__(
            self,
            num_layers,
            d_model,
            n_heads,
            seq_len,
            kernel_size: list[int],
            modes=64,
            random=True,
            d_ff=None,
            dropout=0.1,
            activation=nn.GELU(),
    ):
        super(FEDformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            FEDformerEncoderLayer(
                d_model,
                n_heads,
                seq_len,
                kernel_size,
                modes=modes,
                random=random,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
            ) for _ in range(num_layers)
        ])
        self.layer_norm = SeasonalLayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)
