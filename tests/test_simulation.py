import numpy as np

from tafb.simulation import jain_index


def test_jain_index():
    assert np.isclose(jain_index(np.ones(4)), 1.0)
    assert 0 < jain_index(np.array([1.0, 0.0, 0.0, 0.0])) < 1.0

