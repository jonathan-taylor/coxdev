# coxdev

Fast Cox model computations: the deviance, its gradient and Hessian diagonal
in the linear predictor, the information (and its derivative in a direction)
as matrix-free operators, score draws, residuals, baseline hazard, survfit,
and Harrell's C-index. Breslow or Efron ties, start times, strata, weights.
One C++ library with three front ends: Python (PyPI), R (CRAN) and Julia.

## Layout

- `cpp/include/coxdev.h`, `coxdev_impl.h`: the library. Header-only, all
  inline, in `namespace coxdev`. **This is the source of truth.**
- `cpp/include/coxdev_c_api.h`, `cpp/capi/`: an `extern "C"` API over an
  opaque handle, used by Julia. `cpp/tests/`: standalone C++ tests.
- `python/coxdev/` + `python/coxdev_py.cpp` (pybind11), built with meson
  (`meson.build`, `pyproject.toml`). `python/coxdev/jax.py`: a JAX version.
- `R/coxdev/`: the R package (Rcpp, RcppEigen, R6). Its `inst/include/` and
  `src/coxdev.cpp` are **copies** of `cpp/` — after editing `cpp/`, run
  `R/coxdev/tools/sync_cpp.sh`; CI (`R.yml`) fails if they differ.
  `src/bindings.cpp` is the R glue; `src/coxdev.cpp` is a stub kept for
  glmnet/glmstar builds that list it.
- `julia/CoxDev.jl/`: Julia package over the C API; `deps/build_tarballs.jl`
  is the Yggdrasil recipe for `coxdev_jll`.
- `tests/`: Python tests (pytest), several comparing with R's survival via
  rpy2. `R/coxdev/tests/testthat/`: R tests, mirroring the Python ones.
- `eigen/`: git submodule (`git submodule update --init --recursive`).

## Build and test

```bash
pip install -e . --no-build-isolation        # needs .[dev] installed
python -m pytest tests --test-size=100       # --test-size limits the cases
R CMD INSTALL R/coxdev
cd R/coxdev && Rscript -e 'devtools::test()'
R CMD build R/coxdev && R CMD check --as-cran coxdev_*.tar.gz
```

## Conventions

- Keep Python, R and Julia in step: a feature or behavior change lands in
  all three, with tests in each. R tests compare with values from the Python
  package (`helper-python-reference.R`) and with survival.
- R interface mirrors Python: `CoxDeviance$new(...)` for `CoxDeviance(...)`.
- Versions: Python's comes from `v*` git tags (setuptools_scm; Julia tags
  don't count). R's is in `R/coxdev/DESCRIPTION`. Bump both together, with
  `CHANGELOG.md` (all languages) and `R/coxdev/NEWS.md` (R).
- Pushing a `v*` tag builds the wheels (`build_wheel.yml`) for PyPI.
- Licenses: the repository, Python and C++ are BSD-3-Clause; the R package
  is GPL-2 (for glmnet). `R/coxdev/cran-comments.md` is for CRAN submissions.
- Untracked scratch files litter the working tree; stage paths explicitly
  rather than with `git add <dir>`.
