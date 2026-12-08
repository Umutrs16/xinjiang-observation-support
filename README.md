# Xinjiang observation-support analysis

This repository contains the data-processing and statistical-analysis code for the Xinjiang dryland observation-support comparison, together with the grids and result files needed to check the reported numbers.

It does not contain document-preparation or figure-layout code.

## Check the archived results

```
pip install -r requirements.txt
python verify_results.py
```

Python 3.13.5 was used to produce the archived results. The version is recorded in `.python-version` and is not a pip package. `verify_results.py` recomputes the sample-by-window NDVI slopes, the disjoint 2004–2024 contrast, the flux sign counts, the common GPP-to-ET slopes, the PML-only support sensitivity, the 2024 MOD16 support diagnosis, and the NDVI coverage correlations from `data/` and `results/`.

Experiments A and B compare stored slopes. C-time and C-space recompute slopes from the annual grids.

## What this repository does not rerun

The modules in `xjv/` read preprocessed local stacks and, for the satellite export, Earth Engine. Those stacks and the original scenes are not included. A full refit also needs `BOUNDARY_DIR` and `GEE_PROJECT` in the environment. The archived verification does not refit the 500 inverse-probability draws, the missingness simulation, or the power simulation.

The saved bootstrap draws are in `results/`.
