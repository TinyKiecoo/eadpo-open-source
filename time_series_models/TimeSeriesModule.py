from abc import ABC, abstractmethod
from os import PathLike
import numpy as np
import torch
from ignite.engine import Engine, Events
from ignite.handlers import (
    EarlyStopping,
    ModelCheckpoint,
    global_step_from_engine,
    ReduceLROnPlateauScheduler
)
from torch import nn
from torch.utils.data import DataLoader
from metrics import AverageAnomalyScore
from typing import Literal


class TimeSeriesModule(nn.Module, ABC):
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @abstractmethod
    def trainer(self, optimizer: torch.optim.Optimizer) -> Engine:
        raise NotImplementedError

    @abstractmethod
    def evaluator(self) -> Engine:
        raise NotImplementedError

    @abstractmethod
    def score_anomalies(self, batch, *, reduce: Literal['mean'] | None = 'mean'):
        raise NotImplementedError


def score_anomalies(
        module: TimeSeriesModule,
        train_loader: DataLoader,
        test_loader: DataLoader,
        *,
        device: torch.device | str | int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    module.to(device=device)
    module.eval()
    train_scores, test_scores, test_targets = [], [], []
    with torch.inference_mode():
        for x, _ in train_loader:
            x = x.to(device=device)
            score = module.score_anomalies(x)
            train_scores.append(score.cpu().numpy())
        train_scores = np.concatenate(train_scores)

        for x, y in test_loader:
            x = x.to(device=device)
            score = module.score_anomalies(x)
            test_scores.append(score.cpu().numpy())
            test_targets.append(y.cpu().numpy())
        test_scores = np.concatenate(test_scores)
        test_targets = np.concatenate(test_targets)

    return train_scores, test_scores, test_targets


def train(
        module: TimeSeriesModule,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        *,
        optimizer: torch.optim.Optimizer,
        max_epochs: int,
        checkpoint_dir: PathLike[str] | str,
        es_patience: int,
        lr_patience: int,
        device: torch.device | str | int | None = None,
):
    module.to(device=device)
    trainer = module.trainer(optimizer)
    train_evaluator = module.evaluator()
    test_evaluator = module.evaluator()

    # Add evaluator metrics
    metrics = {
        'anomaly_score': AverageAnomalyScore(output_transform=lambda x: x, device=device)
    }
    for name, metric in metrics.items():
        metric.attach(train_evaluator, name)
        metric.attach(test_evaluator, name)

    # Setup model checkpointing
    checkpoint_handler = ModelCheckpoint(
        checkpoint_dir,
        'checkpoint',
        filename_pattern="{filename_prefix}.{ext}",
        require_empty=False,
        score_function=lambda engine: -engine.state.metrics['anomaly_score'],
        global_step_transform=global_step_from_engine(trainer)
    )
    train_evaluator.add_event_handler(Events.COMPLETED, checkpoint_handler, {'module': module})

    # Setup early stopping
    early_stopping_handler = EarlyStopping(
        patience=es_patience,
        score_function=lambda engine: -engine.state.metrics['anomaly_score'],
        trainer=trainer
    )
    train_evaluator.add_event_handler(Events.COMPLETED, early_stopping_handler)

    # Setup learning rate scheduler
    scheduler = ReduceLROnPlateauScheduler(
        optimizer=optimizer,
        metric_name='anomaly_score',
        mode='min',
        patience=lr_patience,
        trainer=trainer
    )
    train_evaluator.add_event_handler(Events.COMPLETED, scheduler)

    @trainer.on(Events.ITERATION_COMPLETED(every=10))
    def log_training_loss(engine):
        losses_str = ', '.join([f"{k}: {v.item():.4f}" for k, v in engine.state.output.items()])
        print(f"Epoch[{engine.state.epoch}], Iter[{engine.state.iteration}] {losses_str}")

    @trainer.on(Events.EPOCH_COMPLETED(every=1))
    def log_validation_metrics(trainer):
        train_evaluator.run(val_loader)
        metrics = train_evaluator.state.metrics
        metrics_str = ', '.join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"Validation Metrics - Epoch[{trainer.state.epoch}] {metrics_str}")

    @trainer.on(Events.EPOCH_COMPLETED(every=1))
    def log_test_metrics(trainer):
        test_evaluator.run(test_loader)
        metrics = test_evaluator.state.metrics
        metrics_str = ', '.join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"Test Metrics - Epoch[{trainer.state.epoch}] {metrics_str}")

    trainer.run(train_loader, max_epochs=max_epochs)
