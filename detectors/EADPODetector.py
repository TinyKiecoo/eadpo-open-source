from typing import cast

import torch
from torch import nn, Tensor
from torchrl.objectives import ClipPPOLoss
from torch.distributions import Categorical
from tensordict import TensorDictBase
from torchrl.modules import MLP, ProbabilisticActor, SafeProbabilisticTensorDictSequential
from torchrl.data import LazyTensorStorage, SamplerWithoutReplacement, TensorDictReplayBuffer
from tensordict.nn import TensorDictModule, InteractionType

from signals import SignalBase
from time_series_models.TimeSeriesModule import TimeSeriesModule
from detectors.Detector import RLDetectorBase


class _ShardedModule(nn.Module):
    def __init__(
            self,
            ts_module: TimeSeriesModule,
    ):
        super().__init__()
        self._ts_module = ts_module

    def forward(self, x):
        x = self._ts_module.score_anomalies(x, reduce=None)
        return x


class _PolicyModule(nn.Module):
    def __init__(
            self,
            d_in: int,
            num_cells: list[int] | None = None,
    ):
        super().__init__()
        if num_cells is None:
            num_cells = [128, 128]
        self._mlp = MLP(
            in_features=d_in,
            out_features=2,
            num_cells=num_cells,
            activation_class=nn.ReLU,
        )

    def forward(self, x):
        return self._mlp(x)


class EADPODetector(RLDetectorBase):

    def __init__(
            self,
            *,
            d_in: int,
            weight: float | int = 5.0,
            clip_epsilon: float = 0.2,
            entropy_coef: float = 0.01,
            fit_batch_size: int,
            **kwargs
    ):
        super().__init__(**kwargs)
        self._weight = weight
        shared_module = TensorDictModule(
            _ShardedModule(self._ts_module),
            in_keys=['observation'],
            out_keys=['anomaly_score'],
        )

        policy_module = TensorDictModule(
            module=_PolicyModule(d_in),
            in_keys=['anomaly_score'],
            out_keys=['logits'],
        )

        actor = ProbabilisticActor(
            policy_module,
            in_keys=['logits'],
            distribution_class=Categorical,
            return_log_prob=True,
            default_interaction_type=InteractionType.RANDOM,
        )

        self._actor = SafeProbabilisticTensorDictSequential(shared_module, *actor.module)
        sampler = SamplerWithoutReplacement()
        self._buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(
                self._frames_per_batch,
                device='auto',
            ),
            sampler=sampler,
            batch_size=fit_batch_size,
        )
        self._loss_module = ClipPPOLoss(
            actor_network=self._actor,
            critic_network=None,
            clip_epsilon=clip_epsilon,
            loss_critic_type="l2",
            entropy_coef=entropy_coef,
            critic_coef=None,
        )
        self._optimizer = torch.optim.Adam(self._loss_module.parameters(), lr=self._lr)

    def _initialize(self, signal: SignalBase):
        pass

    def __getstate__(self):
        state = super().__getstate__()
        del state['_buffer']
        del state['_optimizer']
        return state

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self._actor(tensordict)

    def _update(self, tensordict: TensorDictBase) -> dict:
        tensordict = tensordict.reshape(-1)
        tensordict['state_value'] = tensordict['next', 'reward']
        probs = torch.softmax(tensordict['logits'], dim=-1)
        tensordict['value_target'] = tensordict['next', 'action_value'] * probs
        tensordict['value_target'] = tensordict['value_target'].sum(dim=-1, keepdim=True)
        tensordict['advantage'] = tensordict['state_value'] - tensordict['value_target']
        tensordict['advantage'] = torch.where(
            cast(Tensor, tensordict['state'] == 1),
            tensordict['advantage'] * self._weight,
            tensordict['advantage']
        )
        log_dict = {}
        episode_rewards = tensordict["next", "episode_reward"][tensordict["next", "done"]]
        if len(episode_rewards) > 0:
            log_dict['reward'] = episode_rewards.mean().item()
        losses = []
        self._buffer.extend(tensordict)
        for i in range(self._optim_steps_per_batch):
            for batch in self._buffer:
                loss_td = self._loss_module(batch)
                loss = loss_td["loss_objective"] + loss_td["loss_entropy"]
                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()
                losses.append(loss.detach().unsqueeze(0))
        log_dict['loss'] = torch.concatenate(losses, dim=0).mean().cpu().item()
        return log_dict
