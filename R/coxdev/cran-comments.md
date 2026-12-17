## Submission

This is an update of coxdev, from 0.4.0 to 0.5.0 (0.4.1 was not submitted).

* New: survival curves at a fixed linear predictor (`survfit()`), martingale
  and deviance residuals, and the log partial likelihood.

* A change of interface: a method called without `sample_weight` now uses the
  object's current weights rather than weights of one. No CRAN package depends
  on coxdev, so nothing on CRAN is affected.

* The header-only C++ library in `inst/include` is now in `namespace coxdev`,
  so packages that use it through `LinkingTo` share no global names with it.
  We make the change now, before glmnet starts using the library.

* License change: from GPL (>= 3) to GPL-2. All copyright holders (the three
  authors) agree to it. It lets glmnet (GPL-2) link to the C++ library through
  `LinkingTo`.

The tests and vignette that compare with survival no longer skip on R-devel:
the guards added in 0.4.0 for survival's October R-devel breakage are removed,
as survival's R-devel checks pass again.

## Test environments

* local macOS (aarch64), R 4.5.3
* GitHub Actions (`.github/workflows/R-CMD-check.yaml`): macOS and Windows with
  R release; Ubuntu with R-devel, R release and R oldrel-1
* win-builder, R-devel

## R CMD check results

0 errors | 0 warnings | 0 notes

## Reverse dependencies

There are no reverse dependencies on CRAN.
