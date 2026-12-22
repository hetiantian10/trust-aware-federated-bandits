from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class LinUCB:
    """Shared-parameter linear UCB using sufficient statistics A and b."""

    def __init__(self, dimension: int, alpha: float, ridge: float) -> None:
        self.alpha = alpha
        self.ridge = ridge
        self.A = np.eye(dimension) * ridge
        self.b = np.zeros(dimension)

    @property
    def theta(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def choose(self, contexts: np.ndarray) -> int:
        inv = np.linalg.inv(self.A)
        mean = contexts @ self.theta
        bonus = self.alpha * np.sqrt(np.einsum("ij,jk,ik->i", contexts, inv, contexts))
        return int(np.argmax(mean + bonus))

    def update(self, x: np.ndarray, reward: float) -> None:
        self.A += np.outer(x, x)
        self.b += x * reward

    def set_statistics(self, A: np.ndarray, b: np.ndarray) -> None:
        self.A = A.copy()
        self.b = b.copy()


@dataclass
class TrustEstimator:
    clients: int
    decay: float
    temperature: float
    floor: float

    def __post_init__(self) -> None:
        self.error = np.zeros(self.clients)
        self.seen = np.zeros(self.clients, dtype=bool)

    def observe(self, client: int, squared_residual: float) -> None:
        if not self.seen[client]:
            self.error[client] = squared_residual
            self.seen[client] = True
        else:
            self.error[client] = self.decay * self.error[client] + (1 - self.decay) * squared_residual

    def weights(self) -> np.ndarray:
        raw = np.exp(-self.error / max(self.temperature, 1e-12))
        return np.maximum(raw, self.floor)

