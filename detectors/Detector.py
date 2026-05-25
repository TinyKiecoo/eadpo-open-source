import hashlib
import pickle
from abc import ABC, abstractmethod
from os import PathLike
from pathlib import Path
from typing import cast, Sized
import numpy as np
import torch
from tensordict import TensorDictBase, TensorDict
from tensordict.nn import TensorDictModuleBase, set_interaction_type, InteractionType
from torchrl.collectors import SyncDataCollector
from torchrl.envs import EnvCreator
from tqdm import tqdm
from torch.utils.data import DataLoader
from ModuleBuilder import ModuleBuilder
from signals import SignalBase, Transform
from time_series_models import TimeSeriesModule
from utils import create_instance


class Detector:
    ALISAS = {
        "AnomalyRatioDetector": "detectors.AnomalyRatioDetector.AnomalyRatioDetector",
        "KSigmaDetector": "detectors.KSigmaDetector.KSigmaDetector",
        "SPOTDetector": "detectors.SPOTDetector.SPOTDetector",
        "DynamicKSigmaDetector": "detectors.DynamicKSigmaDetector.DynamicKSigmaDetector",
        "SarsaDetector": "detectors.SarsaDetector.SarsaDetector",
        "DqnDetector": "detectors.DqnDetector.DqnDetector",
        "AttentionDqnDetector": "detectors.AttentionDqnDetector.AttentionDqnDetector",
        "EADPODetector": "detectors.EADPODetector.EADPODetector",
    }

    def __init__(self, detector: str, **hyperparameters):
        ts_module_dict = hyperparameters.pop("ts_module")
        ts_module = ModuleBuilder.build_module(
            ts_module_dict["module"], **ts_module_dict["hyperparameters"]
        )
        detector = self.ALISAS.get(detector, detector)
        self._instance: DetectorBase = create_instance(
            detector, ts_module=ts_module, **hyperparameters
        )

    def find_anomalies(
        self, signal: SignalBase, device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._instance.find_anomalies(signal, device)

    def fit(
        self,
        signal: SignalBase,
        device: torch.device | str | int,
        checkpoint_path: PathLike | str = None,
    ):
        self._instance.fit(signal, device)
        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)
            with open(checkpoint_path, "wb") as file:
                pickle.dump(self._instance, file)

    def load(self, path: PathLike | str):
        path = Path(path)
        with open(path, "rb") as file:
            self._instance = pickle.load(file)


class DetectorBase(ABC):
    def __init__(
        self,
        *,
        ts_module: TimeSeriesModule,
        ts_module_checkpoint: PathLike | str,
        step: int = 1,
        seq_len: int = 100,
        batch_size: int,
        num_workers: int = 4,
        cache_dir: PathLike | str = ".cache",
    ):
        super(DetectorBase, self).__init__()
        self._ts_module = ts_module
        ts_module_checkpoint = Path(ts_module_checkpoint)
        self._ts_module_checkpoint = ts_module_checkpoint
        self._ts_module.load_state_dict(
            torch.load(ts_module_checkpoint, weights_only=True)
        )
        self._step = step
        self._seq_len = seq_len
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._cache_dir = Path(cache_dir)

    def find_anomalies(
        self, signal: SignalBase, device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dataloader = self._dataloader_transform(signal, shuffle=False)
        return self._find_anomalies(dataloader, device)

    @abstractmethod
    def _find_anomalies(
        self, dataloader: DataLoader, device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    @abstractmethod
    def fit(self, signal: SignalBase, device: torch.device | str | int):
        pass

    def _dataloader_transform(
        self, signal: SignalBase, *, shuffle: bool = False
    ) -> DataLoader:
        transform = Transform(
            "DataLoaderTransform",
            step=self._step,
            seq_len=self._seq_len,
            batch_size=self._batch_size,
            num_workers=self._num_workers,
            shuffle=shuffle,
        )
        return transform(signal)

    def _score_anomalies(
        self, dataloader: DataLoader, device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray]:
        self._ts_module.to(device)
        self._ts_module.eval()
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        dataset = cast(Sized, dataloader.dataset)
        checkpoint_info = (
            f"{self._ts_module_checkpoint.as_posix()}_"
            f"{self._ts_module_checkpoint.stat().st_mtime_ns if self._ts_module_checkpoint.exists() else 'missing'}"
        )
        dataset_info = (
            f"{dataset.__class__.__name__}_{dataset.__len__()}_"
            f"{self._ts_module.__class__.__name__}_{checkpoint_info}"
        )
        dataloader_hash = hashlib.sha256(dataset_info.encode()).hexdigest()
        cache_file = self._cache_dir / f"{dataloader_hash}.npz"

        if cache_file.exists():
            data = np.load(cache_file)
            return data["scores"], data["targets"]

        scores = []
        targets = []
        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(device)
                score = self._ts_module.score_anomalies(x)
                scores.append(score.cpu().numpy())
                targets.append(y.cpu().numpy())
        scores = np.concatenate(scores, axis=0)
        targets = np.concatenate(targets, axis=0)
        np.savez(cache_file, scores=scores, targets=targets)
        return scores, targets


class RLDetectorBase(DetectorBase, TensorDictModuleBase):
    def __init__(
        self,
        *,
        c: float = 0.2,
        env_batch_size,
        max_frames: int = 100,
        seed: int,
        frames_per_batch: int = 1000,
        total_frames: int,
        lr: float = 0.1,
        optim_steps_per_batch: int = 1,
        **kwargs,
    ):
        super(TensorDictModuleBase, self).__init__()
        super(RLDetectorBase, self).__init__(**kwargs)
        self._c = c
        self._env_batch_size = env_batch_size
        self._max_frames = max_frames
        self._seed = seed
        self._frames_per_batch = frames_per_batch
        self._total_frames = total_frames
        self._lr = lr
        self._optim_steps_per_batch = optim_steps_per_batch

    @property
    def device(self):
        return next(self.parameters()).device

    def _find_anomalies(
        self, dataloader: DataLoader, device: torch.device | str | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = []
        targets = []
        scores = []
        self.eval()
        self.to(device)
        with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
            for x, y in dataloader:
                tensordict = TensorDict(
                    {"observation": x}, batch_size=torch.Size([x.shape[0]])
                )
                tensordict = tensordict.to(device)
                tensordict = self(tensordict)
                preds.append(tensordict["action"].cpu().numpy())
                # EADPO writes "anomaly_score" through its _ShardedModule; the
                # SARSA / DQN / Attention-DQN baselines only write action-value
                # keys, so fall back to the underlying perception model when
                # "anomaly_score" is absent.
                if "anomaly_score" in tensordict.keys():
                    score = tensordict["anomaly_score"]
                else:
                    score = self._ts_module.score_anomalies(tensordict["observation"])
                scores.append(score.cpu().numpy())
                targets.append(y.cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        scores = np.concatenate(scores, axis=0)
        targets = np.concatenate(targets, axis=0)
        return scores, preds, targets

    def fit(self, signal: SignalBase, device: torch.device | str | int):
        self._initialize(signal)
        self.to(device)
        env_creator = self._env_transform(signal)
        self.train()
        collector = SyncDataCollector(
            create_env_fn=env_creator,
            env_device=device,
            policy_device=device,
            policy=self,
            frames_per_batch=self._frames_per_batch,
            total_frames=self._total_frames,
            device=device,
            max_frames_per_traj=-1,
        )
        pbar = tqdm(total=self._total_frames)
        for tensordict in collector:
            pbar.update(tensordict.numel())
            log_dict = self._update(tensordict)
            pbar.set_postfix(log_dict)
            collector.update_policy_weights_()

    @abstractmethod
    def _initialize(self, signal: SignalBase):
        raise NotImplementedError

    @abstractmethod
    def _update(self, tensordict: TensorDictBase) -> dict:
        raise NotImplementedError

    def _env_transform(self, signal: SignalBase) -> EnvCreator:
        transform = Transform(
            "EnvTransform",
            step=self._step,
            seq_len=self._seq_len,
            batch_size=self._env_batch_size,
            c=self._c,
            max_frames=self._max_frames,
            seed=self._seed,
        )
        return transform(signal)
