import numpy as np

from src.vrp import newey_west_se


def test_newey_west_without_lags_is_the_iid_standard_error():
    x = np.random.default_rng(1).normal(size=400)
    assert newey_west_se(x, 0) == np.sqrt(np.mean((x - x.mean()) ** 2) / len(x))


def test_newey_west_widens_for_positive_autocorrelation():
    rng = np.random.default_rng(2)
    shocks = rng.normal(size=2000)
    x = np.convolve(shocks, np.ones(4), mode="valid")
    assert newey_west_se(x, 4) > 1.5 * newey_west_se(x, 0)
