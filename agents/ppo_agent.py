"""离散动作 PPO。训练时从策略分布采样，验证和测试时选择概率最大的动作。"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from configs.exp_registry import K_OBS, N_ACTIONS, TRAIN_HYPERPARAMS


@dataclass(frozen=True)
class PPOConfig:
    k: int = K_OBS
    actions: int = N_ACTIONS
    width: int = 64
    gamma: float = TRAIN_HYPERPARAMS["gamma"]
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    adam_eps: float = 1e-5
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_norm: float = 0.5
    epochs: int = 10
    minibatch: int = 100


def _layer(inputs: int, outputs: int, gain: float) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    """Separate policy and value networks on the same 8 × 5 observation."""

    def __init__(self, cfg: PPOConfig = PPOConfig()):
        super().__init__()

        def network(outputs, gain):
            return nn.Sequential(
                nn.Flatten(1),
                _layer(5 * cfg.k, cfg.width, sqrt(2)), nn.Tanh(),
                _layer(cfg.width, cfg.width, sqrt(2)), nn.Tanh(),
                _layer(cfg.width, outputs, gain),
            )

        self.actor = network(cfg.actions, 0.01)
        self.critic = network(1, 1.0)

    def forward(self, obs):
        return Categorical(logits=self.actor(obs)), self.critic(obs).squeeze(-1)

    @torch.inference_mode()
    def mode(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.actor(x).argmax(-1).item())

    @torch.inference_mode()
    def sample(self, obs: np.ndarray, rng: torch.Generator) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        probabilities = self.actor(x).softmax(dim=-1)
        return int(torch.multinomial(probabilities, 1, generator=rng).item())


def compute_gae(rewards, values, next_values, terminated, truncated,
                gamma: float, gae_lambda: float):
    """Time is the first axis. next_values uses the last observation before reset."""
    if not (rewards.shape == values.shape == next_values.shape == terminated.shape == truncated.shape):
        raise ValueError("GAE 数组的形状不一致")
    # A time limit permits bootstrapping. Neither kind of boundary permits
    # contributions from the following episode, even if both flags are true.
    delta = rewards + gamma * torch.where(terminated, 0.0, next_values) - values
    continuation = ~(terminated | truncated)
    advantages = torch.empty_like(delta)
    carry = torch.zeros_like(delta[-1])
    for t in reversed(range(len(rewards))):
        carry = delta[t] + gamma * gae_lambda * continuation[t] * carry
        advantages[t] = carry
    return advantages, advantages + values


def clipped_objective(log_prob, old_log_prob, advantages, clip):
    ratio = torch.exp(log_prob - old_log_prob)
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
    return torch.minimum(ratio * advantages, clipped * advantages).mean()


class PPO:
    def __init__(self, seed: int, cfg: PPOConfig = PPOConfig()):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.model = ActorCritic(cfg)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.shuffle = torch.Generator().manual_seed(seed)
        self.updates = 0

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.cfg
        adv, target = compute_gae(batch["rewards"], batch["values"], batch["next_values"],
                                  batch["terminated"], batch["truncated"], cfg.gamma, cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        obs = batch["obs"].reshape(-1, cfg.k, 5)
        act = batch["actions"].flatten()
        old_logp = batch["log_probs"].flatten()
        adv, target = adv.flatten(), target.flatten()
        stats = []
        for _ in range(cfg.epochs):
            for ix in torch.randperm(len(obs), generator=self.shuffle).split(cfg.minibatch):
                distribution, value = self.model(obs[ix])
                logp = distribution.log_prob(act[ix])
                policy_loss = -clipped_objective(logp, old_logp[ix], adv[ix], cfg.clip)
                value_loss = (value - target[ix]).square().mean()
                entropy = distribution.entropy().mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                self.updates += 1
                with torch.no_grad():
                    diff = logp - old_logp[ix]
                    stats.append((policy_loss.item(), value_loss.item(), entropy.item(),
                                  (diff.exp() - 1.0 - diff).mean().item(),
                                  ((diff.exp() - 1.0).abs() > cfg.clip).float().mean().item()))
        return dict(zip(("policy_loss", "value_mse", "entropy", "approx_kl", "clip_fraction"),
                        np.mean(stats, axis=0).tolist()))
