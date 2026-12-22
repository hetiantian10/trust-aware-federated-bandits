from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .bandit import LinUCB, TrustEstimator
from .environment import SyntheticFederatedBandit


def jain_index(values: np.ndarray) -> float:
    shifted = values - min(0.0, float(values.min())) + 1e-12
    return float(shifted.sum() ** 2 / (len(shifted) * np.square(shifted).sum()))


def run_method(cfg: dict, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    env = SyntheticFederatedBandit(**{k: cfg[k] for k in SyntheticFederatedBandit.__dataclass_fields__})
    local = [LinUCB(cfg["dimension"], cfg["alpha"], cfg["ridge"]) for _ in range(cfg["clients"])]
    global_agent = LinUCB(cfg["dimension"], cfg["alpha"], cfg["ridge"])
    trust = TrustEstimator(cfg["clients"], cfg["trust_decay"], cfg["trust_temperature"], cfg["trust_floor"])
    delta_A = np.zeros((cfg["clients"], cfg["dimension"], cfg["dimension"]))
    delta_b = np.zeros((cfg["clients"], cfg["dimension"]))
    server_A = np.eye(cfg["dimension"]) * cfg["ridge"]
    server_b = np.zeros(cfg["dimension"])
    rewards = np.zeros(cfg["clients"])
    regrets = np.zeros(cfg["clients"])
    communication = 0
    rows = []
    started = time.perf_counter()
    for t in range(cfg["rounds"]):
        current_theta = env.theta(t)
        for client in range(cfg["clients"]):
            contexts = env.contexts[t, client]
            if method == "centralized":
                action = global_agent.choose(contexts)
            else:
                action = local[client].choose(contexts)
            expected = contexts @ current_theta[client]
            observed = env.rewards(t, client)[action]
            reported = env.reported_reward(t, client, observed)
            rewards[client] += observed
            regrets[client] += float(expected.max() - expected[action])
            x = contexts[action]
            if method == "centralized":
                global_agent.update(x, reported)
            else:
                prediction = float(x @ local[client].theta)
                trust.observe(client, (reported - prediction) ** 2)
                local[client].update(x, reported)
                delta_A[client] += np.outer(x, x)
                delta_b[client] += x * reported
        if method in {"federated", "trust_weighted"} and (t + 1) % cfg["sync_interval"] == 0:
            weights = np.ones(cfg["clients"]) if method == "federated" else trust.weights()
            server_A += np.einsum("i,ijk->jk", weights, delta_A)
            server_b += np.einsum("i,ij->j", weights, delta_b)
            for agent in local:
                agent.set_statistics(server_A, server_b)
            communication += cfg["clients"] * (cfg["dimension"] ** 2 + cfg["dimension"]) * 8
            delta_A.fill(0)
            delta_b.fill(0)
        if method == "local":
            communication = 0
        if (t + 1) % cfg["sync_interval"] == 0 or t == cfg["rounds"] - 1:
            estimates = global_agent.theta if method == "centralized" else np.mean([a.theta for a in local], axis=0)
            target = current_theta.mean(axis=0)
            rows.append({"method": method, "seed": cfg["seed"], "round": t + 1, "cumulative_reward": rewards.sum(), "cumulative_regret": regrets.sum(), "mean_client_regret": regrets.mean(), "worst_client_regret": regrets.max(), "regret_std": regrets.std(), "jain_reward_fairness": jain_index(rewards), "parameter_error": np.linalg.norm(estimates - target), "communication_bytes": communication, "runtime_seconds": time.perf_counter() - started, "mean_trust_reliable": float(trust.weights()[~env.unreliable].mean()), "mean_trust_unreliable": float(trust.weights()[env.unreliable].mean()) if env.unreliable.any() else float("nan")})
    clients = pd.DataFrame({"method": method, "seed": cfg["seed"], "client": np.arange(cfg["clients"]), "unreliable": env.unreliable, "cumulative_reward": rewards, "cumulative_regret": regrets, "trust": trust.weights()})
    return pd.DataFrame(rows), clients

