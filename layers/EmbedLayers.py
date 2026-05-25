import torch
import torch.nn as nn
import math


class SeriesValuesEmbedding(nn.Module):
    def __init__(self, d_in, d_out):
        super(SeriesValuesEmbedding, self).__init__()
        self.embedding_conv = nn.Conv1d(
            in_channels=d_in,
            out_channels=d_out,
            kernel_size=3,
            padding=1,
            padding_mode='circular',
            bias=False
        )
        self.reset_parameters()

    def forward(self, x):
        return self.embedding_conv(x.permute(0, 2, 1)).transpose(1, 2)

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.embedding_conv.weight)


class SeriesPositionalEmbedding(nn.Module):
    def __init__(self, d_model, seq_len):
        super(SeriesPositionalEmbedding, self).__init__()
        buffer = torch.zeros(seq_len, d_model).float()
        position = torch.arange(0, seq_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        buffer[:, 0::2] = torch.sin(position * div_term)
        buffer[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        self.register_buffer('pos_emb_buffer', buffer)

    def forward(self, x):
        return self.pos_emb_buffer[:, :x.size(-1)]
