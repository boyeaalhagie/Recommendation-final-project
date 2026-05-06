#!/bin/bash

#SBATCH --job-name=spotify_embed_nmf
#SBATCH --output=spotify_embed_nmf-%j.out
#SBATCH --error=spotify_embed_nmf-%j.err
#SBATCH --time=7-00:00:00
#SBATCH --partition=highmem
#SBATCH --gpus=2
#SBATCH --cpus-per-gpu=12
#SBATCH --account=undergrad_research
## Submit from this folder: `cd embed_cooc_knn && sbatch run.sh -- --embedding-dim 64 --k 40`
## #SBATCH --chdir=/absolute/path/to/<repo>/spotify_parallel_knn/embed_cooc_knn

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/run_embed_cooc_knn.py" ]]; then
  cd "$SLURM_SUBMIT_DIR"
elif [[ -f "${SCRIPT_DIR}/run_embed_cooc_knn.py" ]]; then
  cd "$SCRIPT_DIR"
else
  echo "ERROR: run_embed_cooc_knn.py not found. Submit from embed_cooc_knn via sbatch run.sh" >&2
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
exec "$PYTHON" run_embed_cooc_knn.py "${ARGS[@]}"
