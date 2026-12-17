from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import Unconditional_Quantile_Regression as uqr


@pytest.mark.parametrize("case", ["25", "50", "90", "decimal"])
def test_stata_reference(case):
    # Reproduce tests/reference.do, including coefficient order in stata.txt.
    i = np.arange(1, 121)
    x = pd.DataFrame({"x": i % 7, "z": i % 3 == 1})
    y = i // 4 + i % 7
    if case == "decimal":
        y = y / 7 + i / 101
    tau = .5 if case == "decimal" else int(case) / 100
    opts = dict(width=2.5, error_type="none") if case == "90" else {}
    fit, se = uqr.fit_rif_regression(y, x, tau, method="stata", **opts)
    lines = Path(__file__).with_name("stata.txt").read_text().splitlines()
    expected = [line.split()[-2:] for line in lines if line.split()[1] == case]
    assert list(fit.params.index) == ["const", "x", "z"]
    assert_allclose(np.column_stack([fit.params, se]), np.array(expected, float),
                    atol=1e-12, rtol=0)


@pytest.mark.parametrize("tau,q", [(.1, 1), (.25, 2), (.5, 4), (.9, 9)])
def test_check_loss_minimizer(tau, q):
    y = np.array([9, 5, 1, 3])
    assert uqr.estimate_quantiles(y, tau) == q


def test_integer_rank_roundoff():
    assert uqr.estimate_quantiles(np.arange(100), .29) == 28.5


def test_density_zero_iqr_fallback():
    y = np.array([0.] * 9 + [10.])
    h = .9 * np.sqrt(10) / 10**.2
    expected = (.9 + .1 * np.exp(-50 / h**2)) / (h * np.sqrt(2 * np.pi))
    assert_allclose(uqr.kernel_density_estimate(y, 0), expected)


def test_paper_ties_and_stata_ties():
    y = [1, 2, 2, 2, 3]
    f = (3 + 2 * np.exp(-.5)) / (5 * np.sqrt(2 * np.pi))
    lo, hi = 2 - .5 / f, 2 + .5 / f
    assert_allclose(uqr.rif_quantile(y, .5, width=1), [lo]*4 + [hi])
    assert_allclose(uqr.rif_quantile(y, .5, width=1, method="stata"), [lo] + [hi]*4)


def test_paper_binary_regressor_and_complete_cases():
    x = [0, 0, 1, 1, np.nan, 1]
    y = [1, 2, 3, 4, 100, np.nan]
    fit, se = uqr.fit_rif_regression(y, x, .5, width=1)
    f = (np.exp(-.125) + np.exp(-1.125)) / (2 * np.sqrt(2*np.pi))
    assert_allclose(fit.params, [2.5 - .5/f, 1/f])
    assert_allclose(se, 0, atol=1e-12)


def test_pairs_bootstrap_reestimates_first_stage():
    x = pd.Series(np.arange(30.), index=np.arange(50, 80))
    y = (x - 10)**2
    _, se = uqr.fit_rif_regression(y, x, .5, "bootstrap", 15, random_state=8)
    rng = np.random.default_rng(8)
    draws = []
    for _ in range(15):
        idx = rng.integers(30, size=30)
        model, _ = uqr.fit_rif_regression(y.iloc[idx], x.iloc[idx], .5)
        draws.append(model.params)
    assert_allclose(se, np.std(draws, axis=0, ddof=1))


@pytest.mark.parametrize("tau", [-1, 0, 1, np.nan])
def test_invalid_tau(tau):
    with pytest.raises(ValueError):
        uqr.estimate_quantiles([1, 2], tau)


@pytest.mark.parametrize("kwargs", [dict(method="unknown"), dict(width=0),
                                    dict(error_type="typo"), dict(method="stata"),
                                    dict(error_type="bootstrap", n_bootstraps=1)])
def test_invalid_fit(kwargs):
    with pytest.raises(ValueError):
        uqr.fit_rif_regression([1, 3, 2], [0, 1, 2], .5, **kwargs)


def test_degenerate_data():
    with pytest.raises(ValueError, match="width"):
        uqr.rif_quantile([1, 1], .5)
    with pytest.raises(ValueError, match="density"):
        uqr.rif_quantile([1, 2], .5, width=.001)
    with pytest.raises(ValueError, match="rank"):
        uqr.fit_rif_regression([1, 2, 3], [1, 1, 1], .5)


def test_stata_bootstrap_same_draws(monkeypatch):
    from unittest.mock import Mock

    path = Path(__file__).parent
    rows = np.loadtxt(path / "draws.txt", dtype=int) - 1
    generator = Mock()
    generator.integers.side_effect = rows
    monkeypatch.setattr(np.random, "default_rng", lambda seed: generator)
    i = np.arange(1, 121)
    y = (i // 4 + i % 7) / 7 + i / 101
    x = np.column_stack([i % 7, i % 3 == 1])
    fit, se = uqr.fit_rif_regression(y, x, .5, "bootstrap", 10, method="stata")
    lines = (path / "stata.txt").read_text().splitlines()
    expected = [line.split()[-2:] for line in lines if line.startswith("REF boot ")]
    assert_allclose(np.column_stack([fit.params, se]), np.array(expected, float),
                    atol=1e-12, rtol=0)
