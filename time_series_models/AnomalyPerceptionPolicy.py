from typing import Literal

import torch
from torch import nn
from ignite.engine import Engine

from layers import SeriesValuesEmbedding
from .TimeSeriesModule import TimeSeriesModule
from layers.EmbedLayers import SeriesPositionalEmbedding


class AnomalyPerceptionPolicy(TimeSeriesModule):

    def __init__(
            self,
            d_in,
            d_model,
            num_layers,
            seq_len,
            n_heads,
            decay=0.9,
            d_ff=None,
            dropout=0.1,
            activation=nn.GELU(),
    ):
        self.decay = decay
        super(AnomalyPerceptionPolicy, self).__init__()
        if d_ff is None:
            d_ff = d_model * 4
        # Embedding
        self.value_embed = SeriesValuesEmbedding(d_in, d_model)
        self.pos_embed = SeriesPositionalEmbedding(d_model, seq_len)
        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, activation, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers,
            norm=nn.LayerNorm(d_model),
        )
        # Decoder
        self.reconstruction_projection = nn.Linear(d_model, d_in)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, d_ff, dropout, activation, batch_first=True
        )
        self.prediction_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.prediction_projection = nn.Linear(d_model, d_in)
        self.weights_projection = nn.Linear(d_model, d_model)

    def forward(self, x):
        x = self.value_embed(x)
        x = x + self.pos_embed(x)
        origin_x = x.detach()
        x = x[:, :-1, :]
        x = self.encoder(x)
        # reconstruction
        reconstruction = self.reconstruction_projection(x)
        # prediction
        reconstruction_error = torch.square(origin_x[:, :-1, :] - x.detach())
        epsilon = 1e-10  # 添加小的epsilon值避免除零
        weights = torch.softmax(1 / (reconstruction_error + epsilon), dim=1)
        weights = self.weights_projection(weights)
        prediction = self.prediction_decoder(origin_x[:, -1:, :], x * weights)
        prediction = self.prediction_projection(prediction[:, 0, :])
        # return reconstruction, prediction
        return reconstruction, prediction

    def score_anomalies(self, x, *, reduce: Literal['mean'] | None = 'mean'):
        reconstruction, prediction = self(x)
        reconstruction_error = torch.square(x[:, :-1, :] - reconstruction)
        prediction_error = torch.square(x[:, -1, :] - prediction)
        anomaly_scores = torch.cat([reconstruction_error, prediction_error.unsqueeze(1)], dim=1)
        positions = torch.arange(anomaly_scores.size(1), device=reconstruction_error.device)
        positions = positions.flip(0)
        weights = self.decay ** positions.unsqueeze(0).unsqueeze(-1)  # 1, seq_len, 1
        anomaly_scores = torch.cumsum(anomaly_scores * weights, dim=1) / torch.cumsum(weights, dim=1)
        anomaly_scores = anomaly_scores[:, -1, :]
        if reduce is None:
            return anomaly_scores
        if reduce == 'mean':
            return anomaly_scores.mean(dim=-1)
        raise ValueError(f'Invalid reduce: {reduce}')
        # reconstruction_error = torch.square(x[:, :-1, :] - reconstruction).mean(dim=2)
        # prediction_error = torch.square(x[:, -1, :] - prediction).mean(dim=1)
        # anomaly_scores = torch.cat([reconstruction_error, prediction_error.unsqueeze(-1)], dim=1)
        # # EMA
        # positions = torch.arange(anomaly_scores.size(1), device=reconstruction_error.device)
        # positions = positions.flip(0)
        # weights = self.decay ** positions.unsqueeze(0)  # 1, seq_len
        # anomaly_scores = torch.cumsum(anomaly_scores * weights, dim=1) / torch.cumsum(weights, dim=1)
        # return anomaly_scores[:, -1]

    def trainer(self, optimizer: torch.optim.Optimizer) -> Engine:
        criterion = nn.MSELoss()

        def train_step(engine, batch):
            self.train()
            optimizer.zero_grad()
            x, _ = batch
            x = x.to(device=self.device)
            reconstruction, prediction = self(x)
            reconstruction_loss = criterion(x[:, :-1, :], reconstruction)
            prediction_loss = criterion(x[:, -1, :], prediction)
            alpha = 1 / engine.state.epoch
            loss = reconstruction_loss * (1 - alpha) + prediction_loss * alpha
            loss.backward()
            optimizer.step()
            return {
                'reconstruction_loss': reconstruction_loss,
                'prediction_loss': prediction_loss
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
