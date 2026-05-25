from typing import Literal

import torch
import torch.nn as nn
from ignite.engine import Engine
from layers.EmbedLayers import SeriesValuesEmbedding, SeriesPositionalEmbedding
from layers.AutoformerLayers import AutoformerEncoder
from .TimeSeriesModule import TimeSeriesModule


class Autoformer(TimeSeriesModule):

    def __init__(
            self,
            d_in,
            d_model,
            n_heads,
            num_layers,
            seq_len,
            factor=1,
            d_ff=None,
            moving_avg=25,
            dropout=0.1,
            activation=nn.GELU(),
    ):
        super(Autoformer, self).__init__()
        # Embedding
        self.value_embed = SeriesValuesEmbedding(d_in, d_model)
        self.pos_embed = SeriesPositionalEmbedding(d_model, seq_len)
        # Encoder
        self.encoder = AutoformerEncoder(
            num_layers, d_model, n_heads, factor, d_ff, moving_avg,
            dropout,
            activation,
        )
        self.projection = nn.Linear(d_model, d_in, bias=True)

    def forward(self, x):
        x = self.value_embed(x)
        x = x + self.pos_embed(x)
        x = self.encoder(x)
        x = self.projection(x)
        return x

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
