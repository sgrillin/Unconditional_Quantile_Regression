# Unconditional Quantile Regression (UQR)

## Project Overview

This project implements the methodology proposed by **Sergio Firpo, Nicole M. Fortin, and Thomas Lemieux** in their 2009 paper titled *"Unconditional Quantile Regressions"* (Econometrica, Vol. 77, No. 3). The goal of this project is to provide a Python-based implementation of **Recentered Influence Function (RIF)** regression, which allows researchers to estimate the effect of covariates on the unconditional quantiles of an outcome variable.

### Paper Summary

The paper proposes a new method to evaluate the impact of changes in explanatory variables on quantiles of the unconditional distribution of an outcome variable. The core idea is to compute the **Recentered Influence Function (RIF)** for the quantile of interest and then regress it on the covariates.

The RIF for a quantile $\tau$ is given by:

$$\text{RIF}(y, q_{\tau}) = q_\tau + \frac{\tau - \mathbb{1} (y \leq q_{\tau})}{f_Y(q_\tau)}$$

Where:
- $q_\tau$ is the $\tau^{th}$ quantile of the outcome variable $Y$,
- $\mathbb{1}\{y \leq q_\tau\}$ is an indicator function for whether $y$ is less than or equal to the quantile $q_\tau$,
- $f_Y(q_\tau)$ is the density of the outcome variable $Y$ at the quantile $q_\tau$.

This approach is called **Unconditional Quantile Regression (UQR)** because it directly targets changes in the marginal (unconditional) quantiles of \( Y \), unlike traditional quantile regressions, which model conditional quantiles.

---

## Estimator and Stata compatibility

This implements unweighted RIF-OLS from Firpo, Fortin and Lemieux (2009),
pp. 960–962. It does not implement RIF-Logit, RIF-NP, survey weights or
the paper's CPS sample construction. The tips example illustrates the API.

```python
from Unconditional_Quantile_Regression import fit_rif_regression

# y is a vector and X contains numeric predictors without an intercept.
fit, se = fit_rif_regression(y, X, .5, method="stata")
print(fit.params, se)
fit, boot_se = fit_rif_regression(y, X, .5, method="paper",
                                  error_type="bootstrap", n_bootstraps=200,
                                  random_state=1729)
```

| Option | Default indicator | Storage | Default SE |
|---|---|---|---|
| method="paper" (default) | y <= q | double | conventional OLS |
| method="stata" | y < q | float cutpoint and RIF | HC1 |

The installed Stata 15 MP rifreg 0.1.1 genRIF routine assigns equality to
the upper group. Even one observation at the cutpoint can change slopes.
Stata mode assumes default float storage and requires 25 complete rows.
Use fractional tau in (0, 1). Both modes now use pctile order statistics
(midpoint at integral n*tau) and Gaussian kdensity smoothing. These replace
linear interpolation and SciPy's Scott bandwidth, so previous results can change.
Automatic width is 0.9 times min(sample SD, IQR/1.349) times n^(-1/5),
using SD when IQR is zero. Set width explicitly in outcome units to match
Stata width(). Missing rows are dropped before quantile estimation. Use the
same sample, numeric precision, full-rank predictors and dummy coding in Stata.
Python places the intercept first. Singular designs and singular bootstrap
draws raise errors.

Use error_type="none" for norobust or "huber-white" for HC1. Both condition
on the estimated RIF. For inference accounting for quantile and density
estimation, "bootstrap" resamples rows and refits all stages. Use the returned
SE vector for bootstrap inference, since fit.bse still describes the original
OLS regression. Equal seeds across languages do not ensure identical draws.

## Validation

Install numpy, pandas, statsmodels and pytest. Run `python -m pytest -q tests`.
The example also uses seaborn and downloads tips on first use.

The tests compare coefficients and SE with Stata 15 MP rifreg 0.1.1 at
absolute tolerance 1e-12 on synthetic data. They cover tied and decimal
outcomes, default and fixed bandwidths, HC1, conventional SE and a ten-draw
bootstrap replay. Ten draws are for testing only. To regenerate the fixtures
from the repository root with rifreg installed, run the following in a shell.

```sh
stata-mp -b do tests/reference.do
grep '^REF' reference.log > tests/stata.txt
awk '/^ROW / {printf "%d%s",$2,(++i%120?" ":"\n")}' reference.log > tests/draws.txt
```

## Applications in the literature

If you want to see an example of UQR, check out my 2020 co-authored paper: _"Unconditional quantile regression analysis of UK inbound tourist expenditures"_ with Sharma, Abhijit and Woodward, Richard (Economics Letters)
Available at:

https://bradscholars.brad.ac.uk/bitstream/handle/10454/17530/elmanuscriptR2.pdf?sequence=2&isAllowed=n
