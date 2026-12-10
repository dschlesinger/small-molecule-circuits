#!/bin/bash -l
#
# ============================================================================
#  Slurm (aicr) -- score every latent in both dictionaries against chemical
#  families, token identity and token position, on the ZINC corpus the CLT
#  was actually trained on. Slurm port of scripts/qsub_zinc_families.sh.
#
#      mkdir -p logs                     # Slurm will not create it for you
#      sbatch scripts/sbatch_zinc_families.sh
#
#  EDIT BEFORE SUBMISSION: --account and --partition (and --gres / --constraint
#  if aicr names its GPU types), and OUT_DIR if you want it elsewhere.
#
#  Overrides go through the environment, e.g.
#      sbatch --export=ALL,N_STREAM=200000,N_SCORE=5000 scripts/sbatch_zinc_families.sh
#      sbatch --export=ALL,CKPT_X10=/path/x10.pt,CKPT_X4=/path/x4.pt scripts/sbatch_zinc_families.sh
#
#  Cost (measured on an L40S): the 5M-molecule stream pass is ~30 min at
#  ~2,900 mol/s; the 50k RDKit scoring pass and the --chain pass are CPU-bound
#  and together run roughly 1-1.5 h. The stream counters are cached in
#  OUT_DIR/stream_cache.pt, so a rerun with the same inputs skips that pass.
#
#  GPU: the venv's torch (cu13x) has no sm_70 kernels, so a V100 fails with
#  "no kernel image is available". Slurm has no gpu_c; ask for a newer GPU by
#  type in --gres or by --constraint, whichever aicr uses. The job also checks
#  the compute capability itself and stops before doing any work.
# ============================================================================

#SBATCH --account=<ACCOUNT>            # <-- SET THIS
#SBATCH --partition=<PARTITION>        # <-- SET THIS: a GPU partition
#SBATCH --job-name=zinc_families
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8              # RDKit SMARTS matching is CPU-bound
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                   # e.g. gpu:l40s:1 if aicr types its GPUs
##SBATCH --constraint=<GPU_FEATURE>    # alternative way to exclude V100s
#SBATCH --output=logs/%x.%j.log        # stdout and stderr together
#SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=you@example.edu

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV="${VENV:-${REPO_DIR}/.venv}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/out/zinc_families}"

N_STREAM="${N_STREAM:-5000000}"
N_SCORE="${N_SCORE:-50000}"
RUNS="${RUNS:-aux_x10,aux_x4}"
# Where training wrote them (train.out_dir). Override for a copy elsewhere.
CKPT_X10="${CKPT_X10:-out/clt_aux_x10/ckpt_150000.pt}"
CKPT_X4="${CKPT_X4:-out/clt_aux_x4/ckpt_150000.pt}"
# Space-separated modules to load, if aicr needs any (the torch wheel ships its
# own CUDA runtime, so usually none are required).
MODULES="${MODULES:-}"

cd "${REPO_DIR}"
if [[ -n "${MODULES}" ]]; then
  # shellcheck disable=SC2086
  module load ${MODULES}
fi

if [[ ! -f "${VENV}/bin/activate" ]]; then
  echo "no venv at ${VENV} -- create it on a login node first:" >&2
  echo "  python3 -m venv .venv" >&2
  echo "  .venv/bin/pip install torch" >&2
  echo "  .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

mkdir -p logs "${OUT_DIR}"

export HF_HOME="${REPO_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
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
    echo "set CKPT_X10 / CKPT_X4, e.g. sbatch --export=ALL,CKPT_X10=path/ckpt_150000.pt ..." >&2
    exit 1
  fi
  CKPT_ARGS+=(--ckpt "${RUN}=${CKPT}")
done

echo "================================================================"
echo "job     : ${SLURM_JOB_NAME:-local} (${SLURM_JOB_ID:-none})"
echo "host    : $(hostname)"
echo "started : $(date)"
echo "runs    : ${RUNS}"
echo "stream  : ${N_STREAM}   score: ${N_SCORE}"
echo "out     : ${OUT_DIR}"
nvidia-smi || true
echo "================================================================"

# Fail in seconds, not after model loading, if Slurm handed us a GPU this
# torch build cannot run on.
python - <<'EOF'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("no CUDA device visible to torch")
cc = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
archs = torch.cuda.get_arch_list()
if f"sm_{cc[0]}{cc[1]}" not in archs and not any(
    a.startswith("sm_") and int(a[3:]) // 10 == cc[0] and int(a[3:]) <= cc[0] * 10 + cc[1]
    for a in archs
):
    sys.exit(f"{name} (sm_{cc[0]}{cc[1]}) is not supported by this torch build {archs}")
print(f"gpu     : {name} sm_{cc[0]}{cc[1]}  torch {torch.__version__}")
EOF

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
