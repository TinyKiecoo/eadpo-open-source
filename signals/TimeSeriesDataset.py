import numpy as np
from torch.utils.data import Dataset, ConcatDataset


class _TimeSeriesDataset(Dataset):
    def __init__(
            self,
            data: np.ndarray,
            label: np.ndarray | None = None,
            step: int = 1,
            seq_len: int = 100
    ):
        self._label = label
        if self._label is None:
            self._label = np.zeros(len(data), dtype=np.int8)
        self._data = data
        if len(self._data) != len(self._label):
            raise ValueError("data and label must have the same length")
        self._step = step
        self._seq_len = seq_len

    def __len__(self) -> int:
        return max(0, (len(self._data) - self._seq_len) // self._step + 1)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        start = idx * self._step
        end = start + self._seq_len
        return self._data[start:end], self._label[end - 1]


class TimeSeriesDataset(ConcatDataset):
    def __init__(
            self,
            datas: list[np.ndarray],
            labels: list[np.ndarray] | None = None,
            step: int = 1,
            seq_len: int = 100
    ):
        if labels is None:
            labels = [None] * len(datas)
        if len(datas) != len(labels):
            raise ValueError("data and label must have the same length")
        super().__init__([
            _TimeSeriesDataset(data, label, step, seq_len) for data, label in zip(datas, labels)
        ])
