"""Unweighted linear quantile RIF regression (Firpo, Fortin and Lemieux, 2009)."""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _vector(y):
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("y must be a nonempty finite vector")
    return values


def estimate_quantiles(y, tau):
    """Stata pctile rule, averaging adjacent values at integer ranks."""
    values = _vector(y)
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1")
    rank = tau * len(values)
    nearest = round(rank)
    if 0 < nearest < len(values) and abs(rank - nearest) <= np.spacing(rank):
        return np.partition(values, [nearest - 1, nearest])[nearest - 1:nearest + 1].mean()
    index = min(int(np.ceil(rank)), len(values)) - 1
    return np.partition(values, index)[index]


def kernel_density_estimate(y, q_tau, *, width=None):
    """Gaussian KDE at q_tau with Stata kdensity bandwidth in outcome units."""
    values = _vector(y)
    if not np.isfinite(q_tau):
        raise ValueError("q_tau must be finite")
    if width is None:
        if len(values) < 2:
            raise ValueError("Automatic width requires at least two observations")
        sd = values.std(ddof=1)
        iqr = estimate_quantiles(values, .75) - estimate_quantiles(values, .25)
        scale = min(sd, iqr / 1.349) if iqr > 0 else sd
        width = .9 * scale / len(values)**.2
    if not np.isfinite(width) or width <= 0:
        raise ValueError("KDE width must be positive and finite")
    z = (values - q_tau) / width
    return np.exp(-.5 * z**2).mean() / (np.sqrt(2 * np.pi) * width)


def rif_quantile(y, tau, *, method="paper", width=None):
    """Use <= for the paper or < and float storage for Stata rifreg 0.1.1."""
    values = _vector(y)
    q = estimate_quantiles(values, tau)
    if method == "stata":
        # pctile stores the cutpoint as float under Stata's default set type.
        q = float(np.float32(q))
    elif method != "paper":
        raise ValueError("method must be 'paper' or 'stata'")
    density = kernel_density_estimate(values, q, width=width)
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Invalid quantile density, check width and sample")
    below = values < q if method == "stata" else values <= q
    result = q + (tau - below) / density
    if method == "stata":
        result = result.astype(np.float32).astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite RIF values")
    return result


def fit_rif_regression(y, x, tau, error_type=None, n_bootstraps=1000, *,
                       method="paper", width=None, random_state=None):
    """Return (OLS fit, requested SE) after pairwise row alignment and listwise deletion.

    Supply predictors without an intercept. Bootstrap SE are returned separately
    from the original sample fit. random_state accepts a NumPy seed or Generator.
    """
    if error_type is None:
        error_type = "huber-white" if method == "stata" else "none"
    if error_type not in ("none", "huber-white", "bootstrap"):
        raise ValueError("Unknown error_type")
    if isinstance(y, pd.Series) and isinstance(x, (pd.Series, pd.DataFrame)):
        if not y.index.equals(x.index):
            raise ValueError("Pandas indexes must match")
    values = np.asarray(y, dtype=float)
    frame = pd.DataFrame(x, dtype=float)
    if values.ndim != 1 or len(values) != len(frame):
        raise ValueError("Provide a vector y with one value per row of x")
    keep = ~np.isnan(values) & ~frame.isna().any(axis=1).to_numpy()
    values = _vector(values[keep])
    design = sm.add_constant(frame.loc[keep], has_constant="add")
    matrix = design.to_numpy(dtype=float)
    n, k = matrix.shape
    if method == "stata" and n < 25:
        raise ValueError("rifreg requires at least 25 complete observations")
    if not np.isfinite(matrix).all() or n <= k or np.linalg.matrix_rank(matrix) < k:
        raise ValueError("Require finite, full-rank predictors and positive residual df")

    def transform(sample):
        return rif_quantile(sample, tau, method=method, width=width)

    cov = "HC1" if error_type == "huber-white" else "nonrobust"
    model = sm.OLS(transform(values), design).fit(cov_type=cov, use_t=True)
    if error_type != "bootstrap":
        return model, model.bse

    if not isinstance(n_bootstraps, (int, np.integer)) or n_bootstraps < 2:
        raise ValueError("n_bootstraps must be an integer of at least 2")
    rng = np.random.default_rng(random_state)
    estimates = np.empty((n_bootstraps, k))
    for i in range(n_bootstraps):
        rows = rng.integers(n, size=n)
        coef, _, rank, _ = np.linalg.lstsq(matrix[rows], transform(values[rows]), rcond=None)
        if rank < k:
            raise ValueError(f"Rank-deficient bootstrap sample at draw {i + 1}")
        estimates[i] = coef
    return model, estimates.std(axis=0, ddof=1)
