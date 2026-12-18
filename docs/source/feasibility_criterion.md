# Predicting the Feasibility Boundary

Morán et al. (2019) describe restrictions on the combinations of Df
and kf that FracVAL can generate. PyFracVAL measures how often its own
implementation completes a run under a specified retry and time budget
([initial sweep](hard_regime_boundary_sweep.md) and
[second sweep](boundary_sweep_v2.md)). The model below uses the second
sweep. It predicts completion, which is distinct from meeting an overlap
threshold or a specified accuracy in the radius of gyration.

## Model

`pyfracval/feasibility.py` evaluates a logistic model of per-trial
success:

```
z = b0 + b1·Df + b2·kf + b3·log10(σ) + b4·log10(N)
       + b5·(Df·kf) + b6·(Df·log10(σ))
P(success) = 1 / (1 + e^-z)
```

The interactions let the slopes for kf and log σ vary with Df. In this
fit the kf slope of the log odds is `3.2182 − 7.3129 × Df`, negative
throughout the fitted interval 1.8–2.5. The model cannot reproduce a
reversal there or identify a second failure region at small kf.

The model is fitted by `benchmarks/fit_feasibility_boundary.py` (plain
gradient ascent on the binomial log-likelihood; the design matrix is
840×7, so no optimizer dependency is needed) against the 4200 trials of
`boundary_sweep_v2`.

## Fit quality

Trial-weighted, on the grid it was trained on:

| Metric | Value |
|---|---|
| Mean absolute error in predicted success rate | 0.035 |
| Mean squared error against observed cell rates | 0.01062 |
| Brier score against individual run outcomes | 0.01929 |
| Agreement with the measured ≥50% feasibility call | 97.7% |

The historical `brier_score` field in `feasibility_fit.json` holds the
cell-rate error. For prediction p and observed rate q = successes/trials,
the cell contributes (p − q)² to this error. The mean squared error over
its binary outcomes is (p − q)² + q(1 − q). Average each expression
across cells weighted by trial count to reproduce the two rows.

Of 840 cells, 802 recorded either zero or five completions. Among the
38 cells with both outcomes the model agreed with the observed majority
in 26 (68.4%). This subset was selected using the outcomes, so it only
describes the fit. Evaluate prediction on independently seeded runs,
especially near the transition, before using it to allocate compute.

## Implied Df ceiling

The largest Df with predicted success ≥ 50%, as a function of the
other parameters:

| σ | kf | N=64 | N=256 | N=1024 |
|---|---|---|---|---|
| 1.0 | 0.8 | 2.50 | 2.50 | 2.50 |
| 1.0 | 1.0 | 2.50 | 2.50 | 2.46 |
| 1.0 | 1.4 | 2.50 | 2.41 | 2.31 |
| 1.5 | 0.8 | 2.50 | 2.49 | 2.38 |
| 1.5 | 1.4 | 2.37 | 2.27 | 2.17 |
| 1.9 | 0.8 | 2.50 | 2.40 | 2.29 |
| 1.9 | 1.0 | 2.43 | 2.33 | 2.22 |
| 1.9 | 1.4 | 2.29 | 2.20 | 2.10 |

(2.50 is the top of the fitted grid, not a prediction that generation
fails above it.)

The model reproduces, as a continuous function, the three qualitative
regularities every sweep found: lower kf survives further into high Df,
wider size distributions lower the ceiling, and larger N lowers it
further.

## Use

`run_simulation` calls `feasibility.warn_if_difficult` once per run:

```
WARNING: Requested Df=2.4, kf=1.2, sigma=1.9, N=512 has an estimated
success probability of 0% per attempt. At this kf/sigma/N, Df up to about
2.21 is reliable.
```

The warning is advisory. Here “per attempt” means a **whole run**,
including up to 20 PCA+CCA attempts in the training sweep. The reported
ceiling uses a 50% threshold. A displayed 0% can result from rounding.
The warning includes an extrapolation notice only when the estimated
probability is below the warning threshold. Silence outside the grid
gives no assurance of success.

## Limitations

The fit is interpolation over one grid, against one set of defaults. It
is not a theory and offers no mechanism for why the boundary sits where
it does; a geometric criterion (comparing the required contact distance
Γ against the available surface shell) would be a stronger result and
remains open. Any change that moves the boundary invalidates the
coefficients.

## Implementation notes

To refit after a boundary-moving change, run
`benchmarks/fit_feasibility_boundary.py` and paste the result into
`feasibility.py::_COEFFS`; the script prints the coefficients in the
form the module expects, along with the fit report above.
