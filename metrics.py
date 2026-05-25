from typing import Callable, Literal
import numpy as np
import torch
from ignite.metrics import Metric
from sklearn import metrics


class AverageAnomalyScore(Metric):
    def __init__(
            self,
            output_transform: Callable = lambda x: x,
            device: torch.device | str = 'cpu',
            skip_unrolling: bool = False,
            *,
            epsilon: float = 1e-10
    ):
        super(AverageAnomalyScore, self).__init__(output_transform, device, skip_unrolling)
        self._sum = None
        self._count = None
        self._device = device
        self._epsilon = epsilon

    def reset(self):
        self._sum = torch.tensor(0.0, device=self._device)
        self._count = torch.tensor(0, device=self._device)

    def update(self, output):
        anomaly_score = self._output_transform(output)
        self._sum += anomaly_score.sum()
        self._count += anomaly_score.numel()

    def compute(self):
        return self._sum / (self._count + self._epsilon)


def confusion_matrix(pred: np.ndarray, targets: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = metrics.confusion_matrix(targets, pred).ravel()
    return tn, fp, fn, tp


def precision(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets)
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    return tp / (tp + fp)


def recall(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets)
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    return tp / (tp + fn)


def f1_score(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets)
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    return 2 * tp / (2 * tp + fp + fn)


_REQUIRED_DIRECTIONS = {'forward', 'backward', 'both'}
_FORWARD_DIRECTION = {'forward', 'both'}
_BACKWARD_DIRECTION = {'backward', 'both'}


def adjustment(
        pred: np.ndarray,
        targets: np.ndarray,
        direction: Literal['forward', 'backward', 'both'] = 'both'
) -> tuple[np.ndarray, np.ndarray]:
    if direction not in _REQUIRED_DIRECTIONS:
        raise ValueError(f"direction must be one of {_REQUIRED_DIRECTIONS}, got {direction}")
    forward = direction in _FORWARD_DIRECTION
    backward = direction in _BACKWARD_DIRECTION
    i, length = 0, len(targets)
    while i < length:
        if targets[i] == 1 and pred[i] == 1:
            start, end = i, i
            if forward:
                while end < length - 1 and targets[end + 1] == 1:
                    end += 1
            if backward:
                while start > 0 and targets[start - 1] == 1:
                    start -= 1
            pred[start:end + 1] = 1
            i = end
        i += 1
    return pred, targets


def FNR(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets, direction='forward')
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    return fn / (fn + tp)


def FAR(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets, direction='forward')
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    return fp / (fp + tn)


def ADR(pred: np.ndarray, targets: np.ndarray) -> float:
    pred = pred.copy()
    targets = targets.copy()
    pred, targets = adjustment(pred, targets, direction='forward')
    tn, fp, fn, tp = confusion_matrix(pred, targets)
    far = fp / (fp + tn)
    fnr = fn / (fn + tp)
    return (2 * (1 - far) * (1 - fnr)) / ((1 - far) + (1 - fnr))


def ap(scores: np.ndarray, targets: np.ndarray) -> float:
    return metrics.average_precision_score(targets, scores)


def auc(scores: np.ndarray, targets: np.ndarray) -> float:
    return metrics.roc_auc_score(targets, scores)
