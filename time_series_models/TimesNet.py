from typing import Literal

import torch
from ignite.engine import Engine
from torch import nn
from .TimeSeriesModule import TimeSeriesModule
from layers.TimesNetLayers import TimesBlock
from layers.EmbedLayers import SeriesValuesEmbedding, SeriesPositionalEmbedding


class TimesNet(TimeSeriesModule):

    def __init__(self, d_in, d_model, d_ff, seq_len, num_layers, num_kernels, top_k, activation=nn.GELU()):
        super(TimesNet, self).__init__()
        # Embedding
        self.value_embed = SeriesValuesEmbedding(d_in, d_model)
        self.pos_embed = SeriesPositionalEmbedding(d_model, seq_len)
        self.model = nn.ModuleList([
            TimesBlock(d_model, d_ff, num_kernels, seq_len, top_k, activation) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, d_in, bias=True)
        self.seq_len = seq_len
        self.num_layers = num_layers

    def forward(self, x):
        # Normalization from Non-stationary Transformer
        means = x.mean(1, keepdim=True).detach()
        x_enc = x - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # embedding
        x_enc = self.value_embed(x_enc)
        enc_out = x_enc + self.pos_embed(x_enc)
        # TimesNet
        for i in range(self.num_layers):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # project back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * stdev
        dec_out = dec_out + means
        return dec_out

    def score_anomalies(self, batch, *, reduce: Literal['mean'] | None = 'mean'):
        reconstruction = self(batch)
        reconstruction_error = torch.square(batch - reconstruction)[:, -1, :]
        if reduce is None:
            return reconstruction_error
        if reduce == 'mean':
            return reconstruction_error.mean(dim=-1)
        raise ValueError(f'Invalid reduce: {reduce}')

    def trainer(self, optimizer: torch.optim.Optimizer) -> Engine:
        criterion = nn.MSELoss()

        def train_step(engine, batch):
            self.train()
            x, _ = batch
            x = x.to(device=self.device)
            optimizer.zero_grad()
            reconstruction = self(x)
            reconstruction_loss = criterion(x, reconstruction)
            reconstruction_loss.backward()
            optimizer.step()
            return {
                'reconstruction_loss': reconstruction_loss,
            }

        return Engine(train_step)

    def evaluator(self) -> Engine:
        def validation_step(engine, batch):
            self.eval()
            x, _ = batch
            x = x.to(device=self.device)
            with torch.no_grad():
                x = self.score_anomalies(x)
            return x

        return Engine(validation_step)
