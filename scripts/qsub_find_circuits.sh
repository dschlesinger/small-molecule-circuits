#!/bin/bash -l
#
# ============================================================================
#  BU Shared Computing Cluster (SCC) batch script -- SGE / Open Grid Scheduler.
#  Circuit discovery for PXR *activation* (agonism) on a trained CLT.
#
#      cd /projectnb/<PROJECT>/small-molecule-circuits
#      qsub scripts/qsub_find_circuits.sh
#
#  There is no path to edit: SGE exports SGE_O_WORKDIR (the directory you ran
#  qsub from) and the script cds there. Override with `export REPO_DIR=...`
#  before submitting if you need something else.
#
#  Anything after the script name is forwarded to find_circuits.py:
#      qsub -N pxr_ckpt40k scripts/qsub_find_circuits.sh \
#          --ckpt clt_chemberta/ckpt_40000.pt --out out/pxr_circuits_40k
#
#  Check on it with:  qstat -u $USER       Kill it with:  qdel <JOB_ID>
#  Logs land in:      logs/<JOB_NAME>.<JOB_ID>.log
#
#  ---------------------------------------------------------------------------
#  EDIT BEFORE FIRST SUBMISSION
#    1. "#$ -P <PROJECT>"  -> your SCC project name (run `groups` to list yours)
#    2. "#$ -m ea" mails you on end/abort; delete it, or add "#$ -M you@bu.edu"
#  ---------------------------------------------------------------------------
#
#  THIS IS A CPU JOB. ChemBERTa-77M is 3 layers of d_model 384 and the whole
#  PXR train split is 4,139 molecules, so the forward passes are trivial; the
#  slow parts are the ridge fits over 11,520 latent features and the propagated
#  ablation check, both of which are BLAS-bound. Ask for cores, not a GPU --
#  queueing for a GPU costs more wall clock than the job saves.
#
#  Needs: a trained CLT checkpoint, and data/pxr/ populated by
#      python scripts/download_smiles.py --dataset pxr
# ============================================================================

#$ -P <PROJECT>                    # <-- SET THIS: your SCC project name
#$ -N pxr_circuits                 # job name
#$ -l h_rt=4:00:00                 # wall clock limit (hh:mm:ss)
#$ -pe omp 8                       # CPU cores (BLAS: ridge fits and encoding)
#$ -l mem_per_core=8G              # the pooled latent matrix is N x 11520 float32
#$ -cwd                            # run in, and resolve -o against, the submit dir
#$ -j y                            # merge stderr into stdout
#$ -o logs/$JOB_NAME.$JOB_ID.log   # log file (logs/ must exist -- it does)
#$ -m ea                           # mail on end + abort
## -M your_bu_login@bu.edu         # uncomment and set to override the mail target

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths and config (REPO_DIR is detected; normally nothing to edit here)
# ---------------------------------------------------------------------------
REPO_DIR="${REPO_DIR:-${SGE_O_WORKDIR:-$PWD}}"
VENV="${VENV:-${REPO_DIR}/.venv}"
CKPT="${CKPT:-clt_chemberta/ckpt_35000.pt}"
CSV="${CSV:-data/pxr/pxr-challenge_TRAIN.csv}"
OUT="${OUT:-out/pxr_circuits}"

EXTRA_ARGS=()
EXTRA_ARGS+=("$@")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
cd "${REPO_DIR}"

if [[ ! -f "${VENV}/bin/activate" ]]; then
  echo "no venv at ${VENV} -- create it on a login node first:" >&2
  echo "  module load python3/3.11 && python -m venv .venv" >&2
  echo "  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu" >&2
  echo "  .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

mkdir -p logs out

# Keep HuggingFace caches off the 10 GB home quota.
export HF_HOME="${REPO_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${NSLOTS:-8}"
export MKL_NUM_THREADS="${NSLOTS:-8}"
mkdir -p "${HF_HOME}"

if [[ ! -f "${CSV}" ]]; then
  echo "missing ${CSV} -- fetch it on a login node (compute nodes may have no network):" >&2
  echo "  python scripts/download_smiles.py --dataset pxr" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Provenance -- cheap and saves hours when comparing runs later.
# ---------------------------------------------------------------------------
echo "================================================================"
echo "job        : ${JOB_NAME:-local} (${JOB_ID:-none}) task ${SGE_TASK_ID:-n/a}"
echo "host       : $(hostname)"
echo "started    : $(date)"
echo "ckpt       : ${CKPT}"
echo "csv        : ${CSV}"
echo "out        : ${OUT}"
echo "extra args : ${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"
echo "git commit : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
echo "python     : $(which python)"
echo "cores      : ${NSLOTS:-?}"
echo "================================================================"

python scripts/find_circuits.py \
  --ckpt "${CKPT}" \
  --csv "${CSV}" \
  --out "${OUT}" \
  --device cpu \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "finished   : $(date)"
