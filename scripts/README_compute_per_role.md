Compute per-person per-role composite RPP
=====================================

This folder contains utilities to compute and inspect a per-person, per-role
composite RPP vector. The algorithm uses feature weights = log1p(count), where
`count` is how many people have a non-zero value for that feature within the
role. The weighted vector is L2-normalized.

Main script
-----------

- `scripts/compute_per_role_composite.py`

Example usage
-------------

Compute and save per-role composite for person `100217` as `delegate`:

```bash
/Users/rikhoekstra/gensim_env/bin/python3 scripts/compute_per_role_composite.py \
  --person-id 100217 --role delegate
```

Plotting
--------

Use the helper to generate a PNG from the saved CSV/parquet:

```bash
/Users/rikhoekstra/gensim_env/bin/python3 scripts/plot_per_role_vector.py \
  --person-id 100217 --role delegate
```

Outputs
-------

- Parquet + CSV under `results/individual/composite_rpp/per_role/`
- PNG plots under `results/analysis/composite_rpp/per_role_plots/`

Merge per-person roles
----------------------

We also provide `scripts/merge_person_roles_composite.py` to merge a person's
role-specific RPP vectors (e.g. `delegate` + `president`) into a single
composite vector. Defaults are:

- Feature weighting: `log1p(count)` per role
- Role scalar weights: equal (1.0 each)
- Final normalization: L2

Example:

```bash
/Users/rikhoekstra/gensim_env/bin/python3 scripts/merge_person_roles_composite.py \
  --person-id 100217 --plot
```

Files produced:

- `results/individual/composite_rpp/merged_per_person/person_{id}_merged.parquet`
- `results/individual/composite_rpp/merged_per_person/person_{id}_merged.csv`
- `results/individual/composite_rpp/merged_per_person/person_{id}_merged.yaml` (metadata)
- `results/analysis/composite_rpp/merged_plots/person_{id}_merged.png` (if `--plot`)

Notes on consequences and choices
--------------------------------
See the project documentation or the CLI help for trade-offs between
`feature_weighting` (uniform vs log1p) and `role_weights` (equal vs custom).
