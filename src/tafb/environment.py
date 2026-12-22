from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticFederatedBandit:
    clients: int
    actions: int
    dimension: int
    rounds: int
    heterogeneity: float
    context_shift: float
    drift_round: int
    reward_drift: float
    noise_std: float
    unreliable_fraction: float
    corruption_probability: float
    corruption_scale: float
    seed: int

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        base = rng.normal(size=self.dimension)
        base /= np.linalg.norm(base)
        offsets = rng.normal(size=(self.clients, self.dimension))
        self.theta_before = base + self.heterogeneity * offsets
        drift = rng.normal(size=(self.clients, self.dimension))
        self.theta_after = self.theta_before + self.reward_drift * drift
        self.context_means = self.context_shift * rng.normal(size=(self.clients, self.dimension))
        self.contexts = rng.normal(size=(self.rounds, self.clients, self.actions, self.dimension)) + self.context_means[None, :, None, :]
        norms = np.linalg.norm(self.contexts, axis=-1, keepdims=True)
        self.contexts /= np.maximum(norms, 1.0)
        self.reward_noise = rng.normal(scale=self.noise_std, size=(self.rounds, self.clients, self.actions))
        unreliable_count = round(self.clients * self.unreliable_fraction)
        self.unreliable = np.zeros(self.clients, dtype=bool)
        self.unreliable[rng.choice(self.clients, unreliable_count, replace=False)] = True
        self.corrupt = rng.random((self.rounds, self.clients)) < self.corruption_probability

    def theta(self, t: int) -> np.ndarray:
        return self.theta_before if t < self.drift_round else self.theta_after

    def rewards(self, t: int, client: int) -> np.ndarray:
        return self.contexts[t, client] @ self.theta(t)[client] + self.reward_noise[t, client]

    def reported_reward(self, t: int, client: int, reward: float) -> float:
        if self.unreliable[client] and self.corrupt[t, client]:
            return -self.corruption_scale * reward
        return reward

