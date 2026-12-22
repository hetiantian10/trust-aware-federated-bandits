import numpy as np

from tafb.bandit import LinUCB, TrustEstimator


def test_linucb_learns_direction():
    agent = LinUCB(2, alpha=0.0, ridge=1.0)
    for _ in range(20):
        agent.update(np.array([1.0, 0.0]), 1.0)
    assert agent.choose(np.eye(2)) == 0
    assert agent.theta[0] > agent.theta[1]


def test_trust_downweights_large_residuals():
    trust = TrustEstimator(2, decay=0.9, temperature=1.0, floor=0.05)
    trust.observe(0, 0.01)
    trust.observe(1, 4.0)
    assert trust.weights()[0] > trust.weights()[1]
    assert trust.weights()[1] >= 0.05

