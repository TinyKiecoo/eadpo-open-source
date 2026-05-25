import numpy as np
import torch
from torch.utils.data import DataLoader

from signals import SignalBase
from detectors.Detector import DetectorBase


class AnomalyRatioDetector(DetectorBase):

    def __init__(
            self,
            anomaly_ratio: int | float,
            **kwargs
    ):
        super(AnomalyRatioDetector, self).__init__(**kwargs)
        self._anomaly_ratio = anomaly_ratio

    def _find_anomalies(
            self,
            dataloader: DataLoader,
            device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray]:
        scores, targets = self._score_anomalies(dataloader, device)
        threshold = np.percentile(scores, 100 - self._anomaly_ratio)
        preds = np.where(scores > threshold, 1, 0)
        return scores, preds, targets

    def fit(self, signal: SignalBase, device: torch.device | str | int):
        pass
