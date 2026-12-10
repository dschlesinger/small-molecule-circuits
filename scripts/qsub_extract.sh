#!/bin/bash -l
#
# ============================================================================
#  BU SCC (SGE / Open Grid Scheduler) -- pre-cache MLP activations to disk.
#
#      qsub scripts/qsub_extract.sh
#
#  Only needed if you plan to sweep many transcoder settings over the same
#  corpus; scripts/train_clt.py reads activations from the frozen model by
#  default and needs no cache.
#
#  EDIT BEFORE SUBMISSION: the -P line, REPO_DIR, CONFIG, OUT_DIR, TOKENS.
#
#  DISK: each token costs 2 * L * d * 2 bytes. ChemBERTa-77M (L=3, d=768)
#  => ~9.2 KB/token => ~9.2 GB per million tokens. 50M tokens is ~460 GB, so
#  write to /projectnb/<PROJECT>/ (never to $HOME, 10 GB quota) and check your
#  project quota first with `pquota -u`.
# ============================================================================

#$ -P <PROJECT>                    # <-- SET THIS: your SCC project name
#$ -N clt_extract
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_c=7.5                    # torch cu13x has no sm_70 (V100) kernels
#$ -l gpu_memory=16G               # extraction needs far less GPU RAM than training
#$ -pe omp 8                       # tokenization and numpy writes are CPU-bound
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
#$ -m ea
## -M your_bu_login@bu.edu

# Array variant: shard the corpus across tasks by giving each a different
# --override data.seed and a different --out, then train from all shards.
#   #$ -t 1-4
#   #$ -o logs/$JOB_NAME.$JOB_ID.$TASK_ID.log

set -euo pipefail

# ---------------------------------------------------------------------------
# EDIT
# ---------------------------------------------------------------------------
# SGE sets SGE_O_WORKDIR to the directory you ran qsub from, so submitting
# from the repo needs no edit here. Override by exporting REPO_DIR first.
REPO_DIR="${REPO_DIR:-${SGE_O_WORKDIR:-$PWD}}"
VENV="${VENV:-${REPO_DIR}/.venv}"
CONFIG="configs/chemberta_clt.yaml"
OUT_DIR="/projectnb/<PROJECT>/activations/chemberta"
TOKENS=20000000
SHARD_TOKENS=2000000

module load cuda/12.2
cd "${REPO_DIR}"

if [[ ! -f "${VENV}/bin/activate" ]]; then
  echo "no venv at ${VENV} -- create it on a login node first:" >&2
  echo "  module load python3/3.11 && python -m venv .venv" >&2
  echo "  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu121" >&2
  echo "  .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

mkdir -p logs "${OUT_DIR}"

export HF_HOME="${REPO_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${NSLOTS:-8}"
mkdir -p "${HF_HOME}"

EXTRA=()
if [[ -n "${SGE_TASK_ID:-}" && "${SGE_TASK_ID}" != "undefined" ]]; then
  OUT_DIR="${OUT_DIR}/part${SGE_TASK_ID}"
  mkdir -p "${OUT_DIR}"
  EXTRA+=(--override "data.seed=${SGE_TASK_ID}")
  echo "[sweep] task ${SGE_TASK_ID} -> ${OUT_DIR}"
fi

echo "================================================================"
echo "job     : ${JOB_NAME:-local} (${JOB_ID:-none}) task ${SGE_TASK_ID:-n/a}"
echo "host    : $(hostname)"
echo "started : $(date)"
echo "out     : ${OUT_DIR}"
echo "tokens  : ${TOKENS}"
df -h "${OUT_DIR}" || true
nvidia-smi || true
echo "================================================================"

python scripts/extract_activations.py \
  --config "${CONFIG}" \
  --out "${OUT_DIR}" \
  --tokens "${TOKENS}" \
  --shard-tokens "${SHARD_TOKENS}" \
  ${EXTRA[@]+"${EXTRA[@]}"}

echo "finished : $(date)"
