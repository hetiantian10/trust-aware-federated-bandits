import numpy as np

from tafb.environment import SyntheticFederatedBandit


def make_env(seed: int):
    return SyntheticFederatedBandit(4, 3, 2, 10, 0.2, 0.1, 5, 0.2, 0.1, 0.25, 0.5, 2.0, seed)


def test_environment_is_reproducible_and_oracle_is_known():
    first, second = make_env(7), make_env(7)
    assert np.allclose(first.contexts, second.contexts)
    expected = first.contexts[0, 0] @ first.theta(0)[0]
    assert expected.shape == (3,)

