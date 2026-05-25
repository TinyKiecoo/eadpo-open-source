import torch
from torch import nn
from tensordict.nn import TensorDictSequential
from tensordict import TensorDictBase
from torchrl.objectives import DQNLoss, SoftUpdate
from torchrl.modules import QValueActor, EGreedyModule
from torchrl.data import TensorDictPrioritizedReplayBuffer, LazyTensorStorage
from detectors.Detector import RLDetectorBase
from signals import SignalBase
from time_series_models import TimeSeriesModule


class _Module(nn.Module):
    def __init__(
            self,
            ts_module: TimeSeriesModule,
            d_in: int,
            d_model: int
    ):
        super().__init__()
        self._ts_module = ts_module
        self._ts_module.requires_grad_(False)
        self._weight_projection = nn.Linear(d_in, d_in)

        self._advantage_layers = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2)
        )

        self._value_layers = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )

    def forward(self, x):
        x = self._ts_module.score_anomalies(x, reduce=None)
        weights = self._weight_projection(x)
        weights = torch.softmax(weights, dim=-1)
        x = torch.sum(x * weights, dim=-1, keepdim=True)
        advantage = self._advantage_layers(x)
        value = self._value_layers(x)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class AttentionDqnDetector(RLDetectorBase):
    def __init__(
            self,
            *,
            d_in: int,
            d_model: int = 128,
            annealing_frames: int,
            eps_start: float = 1.0,
            eps_end: float,
            gamma: float = 0.99,
            buffer_size: int,
            alpha: float = 0.7,
            beta: float = 0.7,
            fit_batch_size: int,
            tau: float = 0.01,
            **kwargs
    ):
        super().__init__(**kwargs)
        self._d_in = d_in
        self._d_model = d_model
        self._annealing_frames = annealing_frames
        self._eps_start = eps_start
        self._eps_end = eps_end
        self._greedy_module = None
        self._actor = None
        self._actor_explore = None
        self._loss_module = None
        self._gamma = gamma
        self._buffer = TensorDictPrioritizedReplayBuffer(
            storage=LazyTensorStorage(
                buffer_size,
                device='auto',
            ),
            batch_size=fit_batch_size,
            alpha=alpha,
            beta=beta,
        )
        self._optimizer = None
        self._tau = tau
        self._target_updater = None
        self._warmup_frames = buffer_size

    def _initialize(self, signal: SignalBase):
        env_creater = self._env_transform(signal)
        proof_env = env_creater()
        module = _Module(
            self._ts_module,
            d_in=self._d_in,
            d_model=self._d_model,
        )
        self._actor = QValueActor(
            module,
            in_keys=['observation'],
            spec=proof_env.full_action_spec_unbatched,
        )
        self._greedy_module = EGreedyModule(
            annealing_num_steps=self._annealing_frames,
            eps_init=self._eps_start,
            eps_end=self._eps_end,
            spec=proof_env.full_action_spec_unbatched,
        )
        self._actor_explore = TensorDictSequential([self._actor, self._greedy_module])
        self._loss_module = DQNLoss(
            self._actor,
            double_dqn=True
        )
        self._loss_module.make_value_estimator(gamma=self._gamma)
        self._optimizer = torch.optim.Adam(self._loss_module.parameters(), lr=self._lr)
        self._target_updater = SoftUpdate(self._loss_module, tau=self._tau)

    def __getstate__(self):
        state = super().__getstate__()
        del state['_buffer']
        del state['_optimizer']
        del state['_target_updater']
        return state

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self._actor_explore(tensordict)

    def _update(self, tensordict: TensorDictBase) -> dict:
        tensordict = tensordict.reshape(-1)
        log_dict = {}
        episode_rewards = tensordict["next", "episode_reward"][tensordict["next", "done"]]
        if len(episode_rewards) > 0:
            log_dict['reward'] = episode_rewards.mean().item()
        self._greedy_module.step(tensordict.numel())
        log_dict['eps'] = self._greedy_module.eps.item()
        td_errors = []
        self._buffer.extend(tensordict)
        if len(self._buffer) < self._warmup_frames:
            return log_dict
        for j in range(self._optim_steps_per_batch):
            batch = self._buffer.sample()
            loss_td = self._loss_module(batch)
            td_error = loss_td["loss"]
            self._optimizer.zero_grad()
            td_error.backward()
            self._optimizer.step()
            self._target_updater.step()
            td_errors.append(td_error.detach().unsqueeze(0))
        log_dict['td_error'] = torch.cat(td_errors, dim=0).mean().cpu().item()
        return log_dict
