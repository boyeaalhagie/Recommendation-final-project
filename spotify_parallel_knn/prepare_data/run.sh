#!/bin/bash

#SBATCH --job-name=spotify_prepare
#SBATCH --output=spotify_prepare-%j.out
#SBATCH --error=spotify_prepare-%j.err
#SBATCH --time=1-00:00:00
#SBATCH --partition=highmem
#SBATCH --account=undergrad_research
## Submit from this folder: `cd prepare_data && sbatch run.sh -- --max-slices 30`
## #SBATCH --chdir=/absolute/path/to/<repo>/spotify_parallel_knn/prepare_data

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/run_prepare_data.py" ]]; then
  cd "$SLURM_SUBMIT_DIR"
elif [[ -f "${SCRIPT_DIR}/run_prepare_data.py" ]]; then
  cd "$SCRIPT_DIR"
else
  echo "ERROR: run_prepare_data.py not found. Submit from prepare_data via sbatch run.sh" >&2
  echo "  (SCRIPT_DIR=${SCRIPT_DIR} SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-})" >&2
  exit 1
fi
echo "Working directory: $(pwd)"

: "${CONDA_ENV_NAME:=csc_6711}"
PYTHON="${HOME}/.conda/envs/${CONDA_ENV_NAME}/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: Expected interpreter not found: $PYTHON" >&2
  echo "Set CONDA_ENV_NAME to your env folder under ~/.conda/envs/." >&2
  exit 1
fi

echo "Using Python: $PYTHON"
"$PYTHON" -V

ARGS=()
for a in "$@"; do
  [[ "$a" == "--" ]] && continue
  ARGS+=("$a")
done
exec "$PYTHON" run_prepare_data.py "${ARGS[@]}"
