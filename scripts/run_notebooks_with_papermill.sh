#!/usr/bin/env zsh
# Execute a set of notebooks with papermill (creates executed copies).
# Usage: ./scripts/run_notebooks_with_papermill.sh

set -euo pipefail

# Notebooks to execute (relative to repo root)
NOTEBOOKS=(
  "01_setup_and_loading.ipynb"
  "02_data_transformation.ipynb"
  "03_deputy_analysis.ipynb"
  "04_president_analysis_updated.ipynb"
  "05_deputies_and_persons.ipynb"
)

echo "Checking for papermill..."
if ! command -v papermill >/dev/null 2>&1; then
  echo "papermill not found on PATH. Attempting to install into current Python environment..."
  if command -v python3 >/dev/null 2>&1; then
    python3 -m pip install --user papermill || {
      echo "Automatic install failed. Please install papermill manually: 'python3 -m pip install papermill'"
      exit 2
    }
  else
    echo "python3 not found. Install papermill manually and re-run."
    exit 2
  fi
fi

for nb in "${NOTEBOOKS[@]}"; do
  if [ ! -f "$nb" ]; then
    echo "Skipping missing notebook: $nb"
    continue
  fi
  out="${nb%.ipynb}.executed.ipynb"
  KERNEL_NAME="${KERNEL:-gensim_env}"
  echo "Running papermill: $nb -> $out (kernel=${KERNEL_NAME})"
  papermill "$nb" "$out" -k "$KERNEL_NAME" --progress-bar || {
    echo "papermill failed on $nb" >&2
    exit 3
  }
done

echo "All requested notebooks executed. Executed copies have suffix '.executed.ipynb'."
