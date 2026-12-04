"""Double DQN and IQN-CVaR agents with masked TD targets.

IQN evaluation uses a deterministic midpoint grid scaled by alpha_eval, while
training uses independent uniform quantiles and a pairwise quantile Huber loss.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from agents.encoders import build_encoder
from configs.exp_registry import N_TAU

KAPPA = 1.0
MASK_PENALTY = -1e9


class DDQNNet(nn.Module):
    def __init__(self, encoder_name: str, k: int, n_actions: int = 5):
        super().__init__()
        self.encoder = build_encoder(encoder_name, k)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(obs))


class IQNNet(nn.Module):
    def __init__(self, encoder_name: str, k: int, n_actions: int = 5, n_cos: int = 64, head_hidden: int = 24):
        super().__init__()
        self.encoder = build_encoder(encoder_name, k)
        self.n_cos = int(n_cos)
        self.register_buffer("cos_grid", torch.arange(self.n_cos, dtype=torch.float32) * np.pi)
        self.cos_embedding = nn.Sequential(
            nn.Linear(self.n_cos, self.encoder.out_dim),
            nn.ReLU(),
        )
        self.quantile_head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        batch = obs.shape[0]
        if taus.ndim == 1:
            taus = taus.unsqueeze(0).expand(batch, -1)
        cosine = torch.cos(taus.unsqueeze(-1) * self.cos_grid.view(1, 1, -1))
        phi = self.cos_embedding(cosine)
        psi = self.encoder(obs).unsqueeze(1)
        return self.quantile_head(psi * phi)


class BaseAgent:
    def __init__(
        self,
        online: nn.Module,
        *,
        gamma: float = 0.90,
        lr: float = 5e-4,
        rho: float = 0.005,
        max_grad_norm: float = 10.0,
        seed: int = 0,
        device: str = "cpu",
        config: Optional[dict] = None,
    ):
        self.device = torch.device(device)
        self.online = online.to(self.device)
        self.target = deepcopy(self.online).to(self.device)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.max_grad_norm = float(max_grad_norm)
        self.np_rng = np.random.default_rng(seed)
        self.config = dict(config or {})
        torch.manual_seed(seed)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.online.parameters())

    def _tensor(self, array, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

    def _obs_tensor(self, obs) -> torch.Tensor:
        out = self._tensor(obs, torch.float32)
        return out.unsqueeze(0) if out.ndim == 2 else out

    def soft_update(self):
        with torch.no_grad():
            for target_p, online_p in zip(self.target.parameters(), self.online.parameters()):
                target_p.data.lerp_(online_p.data, self.rho)

    def compute_q(self, obs: torch.Tensor, alpha_eval: float) -> torch.Tensor:
        raise NotImplementedError

    def select_actions(
        self,
        obs,
        safe_mask=None,
        epsilon: float = 0.0,
        alpha_eval: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_t = self._obs_tensor(obs)
        batch = obs_t.shape[0]
        if safe_mask is None:
            mask_np = np.ones((batch, 5), dtype=bool)
        else:
            mask_np = np.asarray(safe_mask, dtype=bool).reshape(batch, 5)
        with torch.no_grad():
            q = self.compute_q(obs_t, float(alpha_eval))
            q_np = q.cpu().numpy()
        raw = np.argmax(q_np, axis=1)
        masked_q = np.where(mask_np, q_np, MASK_PENALTY)
        executed = np.argmax(masked_q, axis=1)
        actions = executed.copy()
        for i in range(batch):
            if float(self.np_rng.random()) < float(epsilon):
                available = np.flatnonzero(mask_np[i])
                if available.size == 0:
                    available = np.array([4], dtype=np.int64)
                actions[i] = int(self.np_rng.choice(available))
        return actions.astype(np.int64), raw.astype(np.int64), q_np.astype(np.float32)

    def attention_weights(self, obs, alpha_eval: float = 1.0):
        obs_t = self._obs_tensor(obs)
        with torch.no_grad():
            _, attn = self.online.encoder(obs_t, return_attention=True)
        return None if attn is None else attn.cpu().numpy()

    def q_values(self, obs, alpha_eval: float = 1.0) -> np.ndarray:
        with torch.no_grad():
            return self.compute_q(self._obs_tensor(obs), float(alpha_eval)).cpu().numpy()

    def update(self, batch: Dict[str, np.ndarray]) -> float:
        raise NotImplementedError

    def _optimize(self, loss: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.soft_update()
        return float(loss.detach().cpu().item())

    def save(self, path: str):
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "config": self.config,
        }, path)

    def load(self, path: str):
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data.get("target", data["online"]))
        self.online.eval()
        self.target.eval()


class DDQNAgent(BaseAgent):
    def compute_q(self, obs: torch.Tensor, alpha_eval: float = 1.0) -> torch.Tensor:
        return self.online(obs)

    def update(self, batch: Dict[str, np.ndarray]) -> float:
        obs = self._tensor(batch["obs"])
        next_obs = self._tensor(batch["next_obs"])
        actions = self._tensor(batch["actions"], torch.long).view(-1, 1)
        rewards = self._tensor(batch["rewards"]).view(-1, 1)
        terminated = self._tensor(batch["terminated"]).view(-1, 1)
        next_mask = self._tensor(batch["next_safe_mask"], torch.bool)
        q_sa = self.online(obs).gather(1, actions)
        with torch.no_grad():
            next_q_online = self.online(next_obs).masked_fill(~next_mask, MASK_PENALTY)
            next_action = next_q_online.argmax(dim=1, keepdim=True)
            next_q = self.target(next_obs).gather(1, next_action)
            target = rewards + self.gamma * (1.0 - terminated) * next_q
        loss = F.smooth_l1_loss(q_sa, target)
        return self._optimize(loss)


class IQNAgent(BaseAgent):
    def __init__(self, *args, alpha_train: float = 1.0, n_tau: int = N_TAU, **kwargs):
        self.alpha_train = float(alpha_train)
        self.n_tau = int(n_tau)
        super().__init__(*args, **kwargs)
        self.config["alpha_train"] = self.alpha_train

    def _eval_taus(self, batch: int, alpha_eval: float) -> torch.Tensor:
        midpoints = (torch.arange(self.n_tau, device=self.device, dtype=torch.float32) + 0.5) / self.n_tau
        return (midpoints * float(alpha_eval)).unsqueeze(0).expand(batch, -1).clamp(1e-6, 1.0)

    def compute_q(self, obs: torch.Tensor, alpha_eval: float = 1.0) -> torch.Tensor:
        taus = self._eval_taus(obs.shape[0], alpha_eval)
        return self.online(obs, taus).mean(dim=1)

    def update(self, batch: Dict[str, np.ndarray]) -> float:
        obs = self._tensor(batch["obs"])
        next_obs = self._tensor(batch["next_obs"])
        actions = self._tensor(batch["actions"], torch.long).view(-1)
        rewards = self._tensor(batch["rewards"]).view(-1, 1)
        terminated = self._tensor(batch["terminated"]).view(-1, 1)
        next_mask = self._tensor(batch["next_safe_mask"], torch.bool)
        b = obs.shape[0]

        tau = torch.rand(b, self.n_tau, device=self.device).clamp(1e-6, 1.0 - 1e-6)
        tau_prime = torch.rand(b, self.n_tau, device=self.device).clamp(1e-6, 1.0 - 1e-6)
        tau_action = (torch.rand(b, self.n_tau, device=self.device) * self.alpha_train).clamp(1e-6, 1.0)

        z = self.online(obs, tau)
        z_sa = z.gather(2, actions.view(b, 1, 1).expand(b, self.n_tau, 1)).squeeze(2)
        with torch.no_grad():
            q_action = self.online(next_obs, tau_action).mean(dim=1)
            q_action = q_action.masked_fill(~next_mask, MASK_PENALTY)
            next_action = q_action.argmax(dim=1)
            z_target = self.target(next_obs, tau_prime)
            z_next = z_target.gather(2, next_action.view(b, 1, 1).expand(b, self.n_tau, 1)).squeeze(2)
            y = rewards + self.gamma * (1.0 - terminated) * z_next

        delta = y[:, None, :] - z_sa[:, :, None]
        abs_delta = delta.abs()
        huber = torch.where(
            abs_delta <= KAPPA,
            0.5 * abs_delta.pow(2),
            KAPPA * (abs_delta - 0.5 * KAPPA),
        ) / KAPPA
        indicator = (delta < 0).to(delta.dtype).detach()
        weight = torch.abs(tau[:, :, None] - indicator)
        loss = (weight * huber).mean()
        return self._optimize(loss)


def build_agent(
    algorithm: str,
    encoder_name: str,
    k: int,
    *,
    alpha_train: float = 1.0,
    seed: int = 0,
    gamma: float = 0.90,
    lr: float = 5e-4,
    rho: float = 0.005,
    max_grad_norm: float = 10.0,
    device: str = "cpu",
):
    config = {
        "algorithm": algorithm,
        "encoder": encoder_name,
        "k": int(k),
        "alpha_train": float(alpha_train),
    }
    if algorithm == "ddqn":
        net = DDQNNet(encoder_name, k)
        return DDQNAgent(
            net, gamma=gamma, lr=lr, rho=rho, max_grad_norm=max_grad_norm,
            seed=seed, device=device, config=config,
        )
    if algorithm == "iqn":
        net = IQNNet(encoder_name, k)
        return IQNAgent(
            net, gamma=gamma, lr=lr, rho=rho, max_grad_norm=max_grad_norm,
            seed=seed, device=device, config=config, alpha_train=alpha_train,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")
