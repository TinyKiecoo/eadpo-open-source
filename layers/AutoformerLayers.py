import torch
import torch.nn as nn
import math
from .FeedForwardLayers import ConvFeedForward


class SeasonalLayerNorm(nn.Module):
    def __init__(self, channels):
        super(SeasonalLayerNorm, self).__init__()
        self.inner = nn.LayerNorm(channels)

    def forward(self, x):
        x_hat = self.inner(x)
        bias = torch.mean(x_hat, dim=1).unsqueeze(1).repeat(1, x.shape[1], 1)
        return x_hat - bias


class MovingAverage(nn.Module):

    def __init__(self, kernel_size, stride):
        super(MovingAverage, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, self.kernel_size // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class SeasonalTrendDecomp(nn.Module):

    def __init__(self, kernel_size):
        super(SeasonalTrendDecomp, self).__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class AutoCorrelation(nn.Module):
    def __init__(self, factor=1):
        super(AutoCorrelation, self).__init__()
        self.factor = factor

    def _time_delay_agg_training(self, values, corr):
        head = values.shape[1]
        channel = values.shape[2]
        length = values.shape[3]
        # find top k
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
        # update corr
        tmp_corr = torch.softmax(weights, dim=-1)
        # aggregation
        tmp_values = values
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            pattern = torch.roll(tmp_values, -int(index[i]), -1)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, head, channel, length)
            )
        return delays_agg

    def _time_delay_agg_inference(self, values, corr):
        batch = values.shape[0]
        head = values.shape[1]
        channel = values.shape[2]
        length = values.shape[3]
        # index init
        init_index = torch.arange(length).unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(batch, head, channel, 1).to(
            values.device
        )
        # find top k
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        # update corr
        tmp_corr = torch.softmax(weights, dim=-1)
        # aggregation
        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            tmp_delay = init_index + delay[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, head, channel, length)
            pattern = torch.gather(tmp_values, dim=-1, index=tmp_delay)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1).repeat(1, head, channel, length)
            )
        return delays_agg

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        if L > S:
            zeros = torch.zeros_like(queries[:, :(L - S), :]).float()
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]
        # period-based dependencies
        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 3, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        # time delay agg
        if self.training:
            V = self._time_delay_agg_training(values.permute(0, 2, 3, 1).contiguous(), corr).permute(0, 3, 1, 2)
        else:
            V = self._time_delay_agg_inference(values.permute(0, 2, 3, 1).contiguous(), corr).permute(0, 3, 1, 2)
        return V.contiguous(), corr.permute(0, 3, 1, 2)


class MultiHeadAutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads, factor=1):
        super(MultiHeadAutoCorrelation, self).__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f'd_model must be divisible by n_heads, but got d_model = {d_model} and n_heads = {n_heads}.'
            )
        self.inner = AutoCorrelation(factor)
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, x):
        queries, keys, values = x, x, x
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner(
            queries,
            keys,
            values,
        )
        out = out.view(B, L, -1)
        return self.out_projection(out)


class AutoformerEncoderLayer(nn.Module):

    def __init__(
            self,
            d_model,
            n_heads,
            factor=1,
            d_ff=None,
            kernel_size=25,
            dropout=0.1,
            activation=nn.GELU()
    ):
        super(AutoformerEncoderLayer, self).__init__()
        if d_ff is None:
            d_ff = d_model * 4
        self.attention = MultiHeadAutoCorrelation(
            d_model, n_heads, factor=factor
        )
        self.feed_forward = ConvFeedForward(d_model, d_ff, activation)
        self.decomp = SeasonalTrendDecomp(kernel_size)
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


class AutoformerEncoder(nn.Module):

    def __init__(
            self,
            num_layers,
            d_model,
            n_heads,
            factor=1,
            d_ff=None,
            kernel_size=25,
            dropout=0.1,
            activation=nn.GELU(),
    ):
        super(AutoformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            AutoformerEncoderLayer(
                d_model,
                n_heads,
                factor=factor,
                d_ff=d_ff,
                kernel_size=kernel_size,
                dropout=dropout,
                activation=activation,
            ) for _ in range(num_layers)
        ])
        self.layer_norm = SeasonalLayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)
