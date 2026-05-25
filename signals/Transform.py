from abc import ABC, abstractmethod
from typing import TypeVar, Generic, Any
from torch.utils.data import DataLoader
from torchrl.envs import EnvCreator
from signals.EarlyAnomalyDetectionEnv import env_creator
from signals.Signal import SignalBase
from signals.TimeSeriesDataset import TimeSeriesDataset
from utils import create_instance

T = TypeVar('T')


class TransformBase(ABC, Generic[T]):

    @abstractmethod
    def transform(self, signal: SignalBase) -> T:
        raise NotImplementedError

    def __call__(self, signal: SignalBase) -> T:
        return self.transform(signal)


class DataLoaderTransform(TransformBase[DataLoader]):
    def __init__(
            self,
            step: int = 1,
            seq_len: int = 100,
            batch_size: int = 128,
            num_workers: int = 4,
            shuffle: bool = False
    ):
        self._step = step
        self._seq_len = seq_len
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._shuffle = shuffle

    def transform(self, signal: SignalBase) -> DataLoader:
        dataset = TimeSeriesDataset(signal.datas, signal.labels, step=self._step, seq_len=self._seq_len)
        dataloader = DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=self._shuffle,
            num_workers=self._num_workers
        )
        return dataloader


class EnvTransform(TransformBase[EnvCreator]):
    def __init__(
            self,
            step: int = 1,
            seq_len: int = 100,
            c: float = 0.2,
            batch_size: int = 128,
            max_frames: int = 1000,
            seed: int = 0
    ):
        self._step = step
        self._seq_len = seq_len
        self._c = c
        self._batch_size = batch_size
        self._max_frames = max_frames
        self._seed = seed

    def transform(self, signal: SignalBase) -> EnvCreator:
        creator = env_creator(
            observation=signal.datas,
            state=signal.labels,
            step=self._step,
            seq_len=self._seq_len,
            c=self._c,
            max_frames=self._max_frames,
            batch_size=self._batch_size,
            seed=self._seed
        )
        return creator


class Transform(TransformBase):
    _AVAILABLE_TRANSFORMS = {
        'DataLoaderTransform': 'signals.Transform.DataLoaderTransform',
        'EnvTransform': 'signals.Transform.EnvTransform'
    }

    def __init__(self, transform: str, **hyperparameters):
        if transform not in self._AVAILABLE_TRANSFORMS:
            raise ValueError(f"Transform {transform} not available")

        self._transform: TransformBase = create_instance(self._AVAILABLE_TRANSFORMS[transform], **hyperparameters)

    def transform(self, signal: SignalBase) -> Any:
        return self._transform.transform(signal)
