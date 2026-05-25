import numpy as np
import torch
from torch import nn
from tensordict import TensorDictBase, TensorDict
from torchrl.data import SamplerWithoutReplacement, TensorDictReplayBuffer, LazyTensorStorage
from torchrl.modules import EGreedyModule
from detectors.Detector import RLDetectorBase
from signals import SignalBase


class SarsaDetector(RLDetectorBase):

    def __init__(
            self,
            *,
            annealing_frames: int,
            eps_start: float = 1.0,
            eps_end: float,
            gamma: float = 0.9,
            level: int = 4,
            clip: float = 100,
            fit_batch_size: int,
            **kwargs
    ):
        super().__init__(**kwargs)
        self._annealing_frames = annealing_frames
        self._eps_start = eps_start
        self._eps_end = eps_end
        self._level = level
        self._Q = nn.Parameter(torch.zeros(level ** self._seq_len, 2), requires_grad=False)
        self.register_buffer('_boundaries', None)
        self._greedy_module = None
        self._clip = clip
        self._gamma = gamma
        self._ts_module.requires_grad_(False)
        self._fit_batch_size = fit_batch_size

    def _initialize(self, signal: SignalBase):
        dataloader = self._dataloader_transform(signal)
        scores, _ = self._score_anomalies(dataloader, self.device)
        max_score = np.max(scores)
        self._boundaries = torch.linspace(0, max_score, self._level + 1)[1:-1].to(self.device)
        env_creater = self._env_transform(signal)
        proof_env = env_creater()
        self._greedy_module = EGreedyModule(
            annealing_num_steps=self._annealing_frames,
            eps_init=self._eps_start,
            eps_end=self._eps_end,
            spec=proof_env.full_action_spec_unbatched,
        )
        sampler = SamplerWithoutReplacement()
        self._buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(self._frames_per_batch, device='auto'),
            sampler=sampler,
            batch_size=self._fit_batch_size,
        )

    def __getstate__(self):
        state = super().__getstate__()
        del state['_buffer']
        return state

    def _observation_key(self, observation: torch.Tensor) -> torch.Tensor:
        scores = self._ts_module.score_anomalies(observation).contiguous()
        discretized_scores = torch.bucketize(scores, self._boundaries).reshape(-1, 1)
        weight = torch.arange(self._seq_len, device=self.device)
        weight = torch.pow(self._level, weight)
        key = torch.sum(weight * discretized_scores, dim=-1)
        return key

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        observation_key = self._observation_key(tensordict['observation'])
        tensordict['action'] = torch.argmax(self._Q[observation_key], dim=-1)
        tensordict = self._greedy_module(tensordict)
        return tensordict

    def _update(self, tensordict: TensorDictBase) -> dict:
        tensordict = tensordict.reshape(-1)
        log_dict = {}
        episode_rewards = tensordict["next", "episode_reward"][tensordict["next", "done"]]
        if len(episode_rewards) > 0:
            log_dict['reward'] = episode_rewards.mean().item()
        self._greedy_module.step(tensordict.numel())
        log_dict['eps'] = self._greedy_module.eps.item()
        td_errors = []
        for j in range(self._optim_steps_per_batch):
            self._buffer.extend(tensordict)
            for batch in self._buffer:
                observation_key = self._observation_key(batch['observation'])
                next_observation_key = self._observation_key(batch['next', 'observation'])
                action = batch['action']
                # SARSA is on-policy: bootstrap with the action actually taken at
                # the next step under the current epsilon-greedy behaviour policy,
                # not with the greedy max as in Q-learning.
                next_td = TensorDict(
                    {"observation": batch['next', 'observation']},
                    batch_size=batch.batch_size,
                ).to(self.device)
                with torch.no_grad():
                    next_td = self(next_td)
                next_action = next_td['action']
                done = batch['next', 'done'].reshape(-1)
                reward = batch['next', 'reward'].reshape(-1)
                current_q = self._Q[observation_key, action]
                next_q = self._Q[next_observation_key, next_action]
                next_q = next_q * (~done.reshape(-1))
                td_target = reward + self._gamma * next_q
                td_error = td_target - current_q
                torch.clamp(td_error, -self._clip, self._clip, out=td_error)
                updates = td_error * self._lr
                flat_indices = self._Q.size(1) * observation_key + action
                self._Q.view(-1).index_add_(0, flat_indices, updates)
                td_errors.append(td_error)
        log_dict['td_error'] = torch.concatenate(td_errors, dim=0).mean().cpu().item()
        return log_dict
