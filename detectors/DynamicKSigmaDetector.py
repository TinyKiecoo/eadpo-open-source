import numpy as np
import torch
from torch.utils.data import DataLoader

from signals import SignalBase
from detectors.KSigmaDetector import KSigmaDetector


class DynamicKSigmaDetector(KSigmaDetector):

    def __init__(
            self,
            window_size: int = 100,
            **kwargs
    ):
        super(DynamicKSigmaDetector, self).__init__(**kwargs)
        self._window_size = window_size

    def _find_anomalies(
            self,
            dataloader: DataLoader,
            device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray]:
        scores, targets = self._score_anomalies(dataloader, device)
        splits = list(range(self._window_size, len(scores), self._window_size))
        score_windows = np.split(scores, splits)
        preds = []
        for score_window in score_windows:
            preds.append(self._find_anomalies_by_ksigma(score_window))
        return np.concatenate(preds), targets

    def fit(self, signal: SignalBase, device: torch.device | str | int):
        pass
