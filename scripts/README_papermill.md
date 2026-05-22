Papermill execution helper

1) Install papermill (recommended in your working Python environment or virtualenv):

```bash
# system or venv python
python3 -m pip install papermill

# or, if you use the provided venv39, activate it first (example):
source venv39/bin/activate
python -m pip install papermill
```

2) Run the shell helper (from repo root):

```bash
chmod +x scripts/run_notebooks_with_papermill.sh
# optionally set the kernel name (defaults to gensim_env)
KERNEL=gensim_env ./scripts/run_notebooks_with_papermill.sh
```

3) Or run the Python helper directly (example using environment variable):

```bash
export KERNEL=gensim_env
python republic_utils/run_papermill.py
```

Optional: if your notebooks reference a missing kernel, rewrite their kernelspecs to `gensim_env`:

```bash
python republic_utils/fix_kernelspecs.py --kernel gensim_env --path .
```

Notes:
- Executed copies are saved with the suffix `.executed.ipynb` next to the originals.
- The helper will skip any missing notebooks and report failures for notebooks
  where execution raised an exception.
