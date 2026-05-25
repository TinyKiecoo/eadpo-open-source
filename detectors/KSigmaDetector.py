import numpy as np
import torch
from torch.utils.data import DataLoader

from signals import SignalBase
from detectors.Detector import DetectorBase


class KSigmaDetector(DetectorBase):

    def __init__(
            self,
            k: int = 4,
            **kwargs
    ):
        super(KSigmaDetector, self).__init__(**kwargs)
        self._k = k

    def _find_anomalies(
            self,
            dataloader: DataLoader,
            device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray]:
        scores, targets = self._score_anomalies(dataloader, device)
        preds = self._find_anomalies_by_ksigma(scores)
        return scores, preds, targets

    def _find_anomalies_by_ksigma(self, window_scores: np.ndarray):
        mean = float(np.mean(window_scores))
        std = float(np.std(window_scores))
        threshold = mean + self._k * std
        return np.where(window_scores > threshold, 1, 0)

    def fit(self, signal: SignalBase, device: torch.device | str | int):
        pass
