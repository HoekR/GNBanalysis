#!/usr/bin/env zsh
# Wrapper: activate gensim_env and run papermill with that kernel
# Usage: ./scripts/run_papermill_gensim.sh path/to/notebook.ipynb [output.ipynb]
set -euo pipefail

NOTEBOOK="$1"
OUT="${2:-${NOTEBOOK%.ipynb}.executed.ipynb}"
ENV_NAME="gensim_env"

echo "Running papermill for: $NOTEBOOK → $OUT using kernel: $ENV_NAME"

# Initialize conda for non-interactive shells (support common install locations)
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [ -f "$HOME/mambaforge/etc/profile.d/conda.sh" ]; then
  source "$HOME/mambaforge/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/opt/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/opt/miniconda3/etc/profile.d/conda.sh"
else
  echo "Warning: could not find conda init script in common locations. If 'conda activate' fails, run this script from a shell where 'conda activate gensim_env' already works." >&2
fi

echo "Activating conda environment: $ENV_NAME"
conda activate "$ENV_NAME"

echo "Ensuring papermill and ipykernel are installed in $ENV_NAME"
python -m pip install --upgrade pip
python -m pip install --upgrade papermill ipykernel jupyter_client

echo "Running papermill (kernel: $ENV_NAME) ..."
papermill "$NOTEBOOK" "$OUT" -k "$ENV_NAME" --log-output --progress-bar

RC=$?
echo "papermill exit code: $RC"
if [ $RC -ne 0 ]; then
  echo "papermill failed. Inspect the output notebook and logs above." >&2
  exit $RC
fi

echo "Done: output saved to $OUT"
