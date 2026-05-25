import numpy as np
import torch
from tensordict import TensorDictBase, TensorDict
from torch import Tensor
from torchrl.data import Composite, Unbounded, Categorical
from torchrl.envs import EnvBase, TransformedEnv, RewardSum, EnvCreator
from signals.TimeSeriesDataset import TimeSeriesDataset
from abc import ABC, abstractmethod


class ObservationSampler(ABC):
    @abstractmethod
    def sample(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def seed(self, seed: int | None) -> None:
        raise NotImplementedError


class TimeSeriesObservationSampler(ObservationSampler):
    def __init__(
            self,
            data: list[np.ndarray],
            label: list[np.ndarray],
            step: int = 1,
            seq_len: int = 100,
    ):
        self._dataset = TimeSeriesDataset(data, label, step, seq_len)
        self._rng = np.random.RandomState()
        self._anomaly_indices, self._normal_indices = self._compute_indices(self._dataset)

    @classmethod
    def _compute_indices(cls, dataset: TimeSeriesDataset) -> tuple[list[int], list[int]]:
        states = np.array([dataset[i][1] for i in range(len(dataset))])
        anomaly_indices: list[int] = np.where(states == 1)[0].tolist()
        normal_indices: list[int] = np.where(states == 0)[0].tolist()
        return anomaly_indices, normal_indices

    def sample(self, state: np.ndarray) -> np.ndarray:
        anomaly_indices = self._rng.choice(self._anomaly_indices, state.size)
        normal_indices = self._rng.choice(self._normal_indices, state.size)
        chosen_indices = np.where(state == 1, anomaly_indices, normal_indices)
        return np.array([self._dataset[i][0] for i in chosen_indices])

    def seed(self, seed: int | None):
        self._rng.seed(seed)


class EarlyAnomalyDetectionEnv(EnvBase):
    def __init__(
            self,
            observation_sampler: ObservationSampler,
            c: float = 0.1,
            batch_size: int = 128,
            max_frames: int = 1000,
    ):
        super().__init__(batch_size=torch.Size([batch_size]), device='cpu')
        self._observation_sampler = observation_sampler
        self._c = c
        self._max_frames = max_frames
        self._generator = torch.Generator()
        self.register_buffer("_attack_frame", torch.zeros(self.batch_size, dtype=torch.int32))
        self.register_buffer("_current_frame", torch.zeros(self.batch_size, dtype=torch.int32))
        self.full_observation_spec = Composite(
            observation=Unbounded(
                shape=self.batch_size + torch.Size(self._observation_sampler.sample(np.array([1])).shape[1:]),
                dtype=torch.float32,
            ),
            state=Categorical(
                n=2,
                dtype=torch.int8,
                shape=self.batch_size + torch.Size([1])
            ),
            shape=self.batch_size,
        )
        self.full_action_spec = Composite(
            action=Categorical(
                n=2,
                dtype=torch.int8,
                shape=self.batch_size
            ),
            shape=self.batch_size,
        )
        self.full_reward_spec = Composite(
            reward=Unbounded(
                dtype=torch.float32,
                shape=self.batch_size + torch.Size([1]),
            ),
            action_value=Unbounded(
                dtype=torch.float32,
                shape=self.batch_size + torch.Size([2]),
            ),
            shape=self.batch_size,
        )
        self.full_done_spec = Composite(
            done=Categorical(
                n=2,
                dtype=torch.bool,
                shape=self.batch_size + torch.Size([1]),
            ),
            terminated=Categorical(
                n=2,
                dtype=torch.bool,
                shape=self.batch_size + torch.Size([1]),
            ),
            truncated=Categorical(
                n=2,
                dtype=torch.bool,
                shape=self.batch_size + torch.Size([1]),
            ),
            shape=self.batch_size,
        )

    def _observation(self, state: torch.Tensor) -> torch.Tensor:
        obs = self._observation_sampler.sample(state.cpu().numpy())
        return torch.from_numpy(obs).to(self.device)

    def _set_seed(self, seed: int | None) -> None:
        self._observation_sampler.seed(seed)
        self._generator.manual_seed(seed)

    def _reset(self, tensordict: TensorDictBase, **kwargs) -> TensorDictBase:
        reset = tensordict.get('_reset') if tensordict is not None else torch.ones(
            self.batch_size + torch.Size([1]), dtype=torch.bool, device=self.device
        )
        reset = reset.reshape(-1)

        self._attack_frame = torch.where(
            reset,
            torch.randint(0, self._max_frames, size=self.batch_size, generator=self._generator).to(self.device),
            self._attack_frame
        )
        self._current_frame = torch.where(
            reset,
            torch.zeros(self.batch_size, dtype=torch.int32).to(self.device),
            self._current_frame
        )
        state = (self._current_frame >= self._attack_frame).to(torch.int8)
        done = torch.zeros(self.batch_size, dtype=torch.bool).reshape(-1, 1).to(self.device)
        source = {
            'state': state.reshape(-1, 1),
            'observation': self._observation(state),
            'done': done,
            'terminated': done.clone(),
            'truncated': done.clone()
        }
        return TensorDict(source, batch_size=self.batch_size).to(self.device)

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        prior_state: Tensor = tensordict['state'].reshape(-1)
        action: Tensor = tensordict['action']
        self._current_frame += 1
        truncated = (action == 1).reshape(-1, 1)
        terminated = (self._current_frame >= self._max_frames).reshape(-1, 1)
        done = terminated | truncated
        reward = torch.zeros(self.batch_size, dtype=torch.float32).to(self.device)
        reward[(action == 1) & (prior_state == 0)] = -1.0
        reward[(action == 0) & (prior_state == 1)] = -self._c
        reward[(action == 1) & (prior_state == 1)] = 1.0
        state = (self._current_frame >= self._attack_frame).to(dtype=torch.int8, device=self.device)
        action_value_0 = torch.where(state == 1, -self._c, 0)
        action_value_1 = torch.where(state == 1, 1, -1.0)
        action_value = torch.stack([action_value_0, action_value_1], dim=-1)
        source = {
            'state': state.reshape(-1, 1),
            'observation': self._observation(state),
            'done': done,
            'terminated': terminated,
            'truncated': truncated,
            'reward': reward.reshape(-1, 1),
            'action_value': action_value
        }
        return TensorDict(source, batch_size=self.batch_size).to(self.device)


def env_creator(
        observation: list[np.ndarray],
        state: list[np.ndarray],
        seed: int,
        step: int = 1,
        seq_len: int = 100,
        c: float = 0.2,
        max_frames: int = 1000,
        batch_size: int = 128,
):
    observation_sampler = TimeSeriesObservationSampler(observation, state, step, seq_len)

    def _make_env():
        nonlocal seed
        env = EarlyAnomalyDetectionEnv(observation_sampler, c, batch_size, max_frames)
        env = TransformedEnv(env)
        env.append_transform(RewardSum(in_keys=['reward']))
        env.set_seed(seed)
        seed += 1
        return env

    return EnvCreator(_make_env)
