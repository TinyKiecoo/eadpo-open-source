from abc import ABC, abstractmethod
from os import PathLike
from pathlib import Path
from typing import Literal
import numpy as np
from sklearn.preprocessing import StandardScaler


class SignalBase(ABC):
    _REQUIRED_FILES = ['train.npy', 'test.npy', 'label.npy']

    @property
    @abstractmethod
    def signal(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def root(self) -> Path:
        raise NotImplementedError

    @property
    @abstractmethod
    def datas(self) -> list[np.ndarray]:
        raise NotImplementedError

    @property
    @abstractmethod
    def labels(self) -> list[np.ndarray] | None:
        raise NotImplementedError

    @classmethod
    def _find_sub_signals_path(cls, root: Path) -> list[Path]:
        sub_signals = []
        for current, _, _ in root.walk():
            if all((current / file).exists() for file in cls._REQUIRED_FILES):
                sub_signals.append(current)
        return sorted(sub_signals, key=lambda path: path.relative_to(root).as_posix())

    @classmethod
    def _load_signal(cls, root: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        train = [np.load(root.joinpath('train.npy')).astype(np.float32)]
        test = np.load(root.joinpath('test.npy')).astype(np.float32)
        label = np.load(root.joinpath('label.npy')).astype(np.int8)
        diff = np.diff(label)
        indices = np.where(diff == -1)[0] + 1
        test = np.split(test, indices)
        label = np.split(label, indices)
        return train, test, label

    @classmethod
    def _standardize_data(
            cls,
            trains: list[np.ndarray],
            tests: list[np.ndarray],
            distribution_shift: bool
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        train_ndarray = np.concatenate(trains, axis=0)
        test_ndarray = np.concatenate(tests, axis=0)
        train_scaler = StandardScaler()
        train_scaler.fit(train_ndarray)
        for idx in range(len(trains)):
            trains[idx] = train_scaler.transform(trains[idx])

        if distribution_shift:
            test_scaler = StandardScaler()
            test_scaler.fit(test_ndarray)
            for idx in range(len(tests)):
                tests[idx] = test_scaler.transform(tests[idx])
        else:
            for idx in range(len(tests)):
                tests[idx] = train_scaler.transform(tests[idx])

        return trains, tests


class Signal(SignalBase):
    _REQUIRED_SPLIT = ['train', 'test']
    _REQUIRED_SIGNALS = {
        'C-1', 'C-2', 'D-14', 'D-15', 'D-16', 'F-4', 'F-5', 'F-7', 'F-8', 'M-1',
        'M-2', 'M-3', 'M-4', 'M-5', 'M-6', 'M-7', 'P-10', 'P-11', 'P-14', 'P-15',
        'S-2', 'T-4', 'T-5', 'T-8', 'T-9', 'T-12', 'T-13', 'MSL',
        'A-1', 'A-2', 'A-3', 'A-4', 'A-5', 'A-6', 'A-7', 'A-8', 'A-9', 'B-1',
        'D-1', 'D-11', 'D-12', 'D-13', 'D-2', 'D-3', 'D-4', 'D-5', 'D-6', 'D-7',
        'D-8', 'D-9', 'E-1', 'E-10', 'E-11', 'E-12', 'E-13', 'E-2', 'E-3', 'E-4',
        'E-5', 'E-6', 'E-7', 'E-8', 'E-9', 'F-1', 'F-2', 'F-3', 'G-1', 'G-2',
        'G-3', 'G-4', 'G-6', 'G-7', 'P-1', 'P-2', 'P-3', 'P-4', 'P-7', 'R-1',
        'S-1', 'T-1', 'T-2', 'T-3', 'SMAP',
        'machine-1-1', 'machine-1-2', 'machine-1-3', 'machine-1-4', 'machine-1-5',
        'machine-1-6', 'machine-1-7', 'machine-1-8', 'machine-2-1', 'machine-2-2',
        'machine-2-3', 'machine-2-4', 'machine-2-5', 'machine-2-6', 'machine-2-7',
        'machine-2-8', 'machine-2-9', 'machine-3-1', 'machine-3-2', 'machine-3-3',
        'machine-3-4', 'machine-3-5', 'machine-3-6', 'machine-3-7', 'machine-3-8',
        'machine-3-9', 'machine-3-10', 'machine-3-11', 'SMD',
        'SWaT',
        'WADI'
    }

    # todo update MSL and SMAP from https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl

    def __init__(
            self,
            signal: str,
            *,
            split: Literal['train', 'test'] = 'train',
            root: PathLike | str = 'datasets',
            distribution_shift: bool = False,
    ):
        if signal not in self._REQUIRED_SIGNALS:
            raise ValueError(f"Signal {signal} is not a valid signal")
        self._signal = signal
        self._root = Path(root)
        try:
            signal_path = next(self.root.rglob(signal))
        except StopIteration:
            # todo auto download from kaggle
            # this Error will be removed in the future
            raise ValueError(f"Signal {signal} not found in {root}")
        sub_signals_path = self._find_sub_signals_path(signal_path)
        trains: list[np.ndarray] = []
        tests: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        # Load signals
        for sub_signal_path in sub_signals_path:
            train, test, label = self._load_signal(sub_signal_path)
            trains.extend(train)
            tests.extend(test)
            labels.extend(label)
        trains, tests = self._standardize_data(trains, tests, distribution_shift)
        if split == 'train':
            self._datas = trains
            self._labels = None
        else:
            self._datas = tests
            self._labels = labels

    @property
    def signal(self) -> str:
        return self._signal

    @property
    def root(self) -> Path:
        return self._root

    @property
    def datas(self) -> list[np.ndarray]:
        return self._datas

    @property
    def labels(self) -> list[np.ndarray] | None:
        return self._labels


class SupervisedSignal(SignalBase):
    _REQUIRED_SIGNALS = {'MSL', 'SMAP', 'SMD', 'SWaT', 'WADI'}

    def __init__(
            self,
            signal: str,
            *,
            split: Literal['train', 'test'] = 'train',
            root: PathLike | str = 'datasets',
            distribution_shift: bool = False,
            test_size: float = 0.5
    ):
        signal_ = Signal(signal, split='test', root=root, distribution_shift=distribution_shift)
        if signal_.signal not in self._REQUIRED_SIGNALS:
            raise ValueError(f"Signal {signal} is not a valid signal")
        self._signal = signal_.signal
        self._root = signal_.root
        if test_size < 0 or test_size > 1:
            raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
        test_length = int(len(signal_.datas) * test_size)
        if test_length == 0:
            raise ValueError(f"test_size is too small, got {test_size}")
        tests = signal_.datas[:test_length]
        test_labels = signal_.labels[:test_length]
        # trains = signal_.datas[test_length:]
        # train_labels = signal_.labels[test_length:]
        if split == 'train':
            self._datas = signal_.datas
            self._labels = signal_.labels
        else:
            self._datas = tests
            self._labels = test_labels

    @property
    def signal(self) -> str:
        return self._signal

    @property
    def root(self) -> Path:
        return self._root

    @property
    def datas(self) -> list[np.ndarray]:
        return self._datas

    @property
    def labels(self) -> list[np.ndarray]:
        return self._labels
