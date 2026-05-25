import math
from typing import Literal

import torch
from ignite.engine import Engine
from torch import nn
from layers.EmbedLayers import SeriesPositionalEmbedding
from time_series_models.TimeSeriesModule import TimeSeriesModule


class TranAD(TimeSeriesModule):
    def __init__(self, d_in, seq_len, num_layers=1, n_heads=None, d_ff=16, dropout=0.1):
        super(TranAD, self).__init__()
        if n_heads is None:
            n_heads = d_in
        self.d_in = d_in
        self.pos_embed = SeriesPositionalEmbedding(2 * d_in, seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=2 * d_in, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=2 * d_in, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True
        )
        self.decoder1 = nn.TransformerDecoder(decoder_layer, num_layers)
        self.decoder2 = nn.TransformerDecoder(decoder_layer, num_layers)
        self.fcn = nn.Linear(2 * d_in, d_in)

    def encode(self, x, c):
        x_enc = torch.cat((x, c), dim=2)
        # may be a Emb
        x_enc = x_enc * math.sqrt(self.d_in)
        # pos Emb
        x_enc = self.pos_embed(x_enc) + x_enc
        memory = self.encoder(x_enc)
        tgt = x[:, -1:, :].repeat(1, 1, 2)
        return tgt, memory

    def forward(self, x):
        # B L E
        # Phase 1 - Without anomaly scores
        c = torch.zeros_like(x)
        x1 = self.fcn(self.decoder1(*self.encode(x, c)))
        # Phase 2 - With anomaly scores
        c = (x1 - x) ** 2
        x2 = self.fcn(self.decoder2(*self.encode(x, c)))
        return x1[:, 0, :], x2[:, 0, :]

    def score_anomalies(self, batch, *, reduce: Literal['mean'] | None = 'mean'):
        recon1, recon2 = self(batch)
        reconstruction_error = torch.square(batch[:, -1, :] - recon2)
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
            recon1, recon2 = self(x)
            reconstruction_loss1 = criterion(x[:, -1, :], recon1)
            reconstruction_loss2 = criterion(x[:, -1, :], recon2)
            reconstruction_loss = 0.5 * reconstruction_loss1 + reconstruction_loss2 * 0.5
            reconstruction_loss.backward()
            optimizer.step()
            return {
                'reconstruction_loss1': reconstruction_loss1,
                'reconstruction_loss2': reconstruction_loss2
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
