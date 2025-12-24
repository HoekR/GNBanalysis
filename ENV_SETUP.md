Create and register the `gensim_env` environment used for notebook execution

Conda (recommended):

```bash
# create the environment (uses conda-forge packages)
conda env create -f environment.yml
# activate
conda activate gensim_env
# register the kernel so nbclient/jupyter can use it
python -m ipykernel install --user --name gensim_env --display-name "gensim_env"
```

Virtualenv / pip (alternative):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name gensim_env --display-name "gensim_env"
```

Notes:
- `environment.yml` pins Python 3.10 and common data science packages used by the project.
- If you rely on system-level binary wheels (e.g., `pyarrow`), prefer Conda for predictable installs.
- After creating the environment you can run the notebooks headlessly as shown in the repository README or by using `nbclient`.
