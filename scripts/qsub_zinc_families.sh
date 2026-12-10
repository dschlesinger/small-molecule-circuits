#!/bin/bash -l
#
# ============================================================================
#  BU SCC (SGE / Open Grid Scheduler) -- score every latent in both
#  dictionaries against chemical families, token identity and token position,
#  on the ZINC corpus the CLT was actually trained on.
#
#      qsub scripts/qsub_zinc_families.sh
#
#  EDIT BEFORE SUBMISSION: the -P line, and OUT_DIR if you want it off $HOME.
#
#  Cost: the 5M-molecule statistics pass is one forward pass of a 3-layer
#  ChemBERTa plus two CLT encodes, no RDKit -- GPU-bound, a few thousand
#  molecules/s. The 50k scoring pass is RDKit-bound (42 SMARTS per molecule,
#  single-threaded) and is the part that does NOT scale, so raise --n-score
#  only with the wall clock in mind. The optional --chain pass repeats the
#  50k RDKit work once.
#
#  DISK: tiny. The report is a few tens of MB of JSON; no activations are
#  written. $HOME is fine for the output.
# ============================================================================

#$ -P <PROJECT>                    # <-- SET THIS: your SCC project name
#$ -N zinc_families
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_c=7.5                    # torch cu13x has no sm_70 (V100) kernels
#$ -l gpu_memory=16G
#$ -pe omp 8                       # RDKit SMARTS matching is CPU-bound
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
#$ -m ea
## -M your_bu_login@bu.edu

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SGE_O_WORKDIR:-$PWD}}"
VENV="${VENV:-${REPO_DIR}/.venv}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/out/zinc_families}"

N_STREAM="${N_STREAM:-5000000}"
N_SCORE="${N_SCORE:-50000}"
RUNS="${RUNS:-aux_x10,aux_x4}"
# Where training wrote them (train.out_dir). Override for a copy elsewhere.
CKPT_X10="${CKPT_X10:-out/clt_aux_x10/ckpt_150000.pt}"
CKPT_X4="${CKPT_X4:-out/clt_aux_x4/ckpt_150000.pt}"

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

CKPT_ARGS=()
for RUN in ${RUNS//,/ }; do
  case "${RUN}" in
    aux_x10) CKPT="${CKPT_X10}" ;;
    aux_x4)  CKPT="${CKPT_X4}" ;;
    *) echo "unknown run: ${RUN}" >&2; exit 1 ;;
  esac
  if [[ ! -s "${CKPT}" ]]; then
    echo "missing or empty checkpoint for ${RUN}: ${REPO_DIR}/${CKPT}" >&2
    echo "set CKPT_X10 / CKPT_X4, e.g. qsub -v CKPT_X10=path/ckpt_150000.pt ..." >&2
    exit 1
  fi
  CKPT_ARGS+=(--ckpt "${RUN}=${CKPT}")
done

echo "================================================================"
echo "job     : ${JOB_NAME:-local} (${JOB_ID:-none})"
echo "host    : $(hostname)"
echo "started : $(date)"
echo "runs    : ${RUNS}"
echo "stream  : ${N_STREAM}   score: ${N_SCORE}"
echo "out     : ${OUT_DIR}"
nvidia-smi || true
echo "================================================================"

python scripts/zinc_family_scoring.py \
  --runs "${RUNS}" \
  "${CKPT_ARGS[@]}" \
  --n-stream "${N_STREAM}" \
  --n-score "${N_SCORE}" \
  --families all \
  --chain 5 \
  --link \
  --batch-size 128 \
  --out "${OUT_DIR}"

echo "finished : $(date)"
