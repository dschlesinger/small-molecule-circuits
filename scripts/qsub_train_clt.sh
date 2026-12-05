#!/bin/bash -l
#
# ============================================================================
#  BU Shared Computing Cluster (SCC) batch script -- SGE / Open Grid Scheduler.
#  The SCC uses qsub, NOT SLURM. Submit with:
#
#      cd /projectnb/<PROJECT>/small-molecule-circuts
#      qsub scripts/qsub_train_clt.sh
#
#  Check on it with:  qstat -u $USER       Kill it with:  qdel <JOB_ID>
#  Logs land in:      logs/clt_chemberta.<JOB_ID>.log
#
#  ---------------------------------------------------------------------------
#  EDIT BEFORE FIRST SUBMISSION
#    1. "#$ -P <PROJECT>"  -> your SCC project name (run `groups` to list yours)
#    2. "#$ -m ea" mails you on end/abort; delete it, or add "#$ -M you@bu.edu"
#    3. REPO_DIR and CONFIG below
#    4. h_rt: SCC kills the job at this wall clock limit. 24h is below the
#       12h shared-GPU default limit only if your project has the longer queue;
#       if the job is rejected, drop to 12:00:00 and use --resume.
#  ---------------------------------------------------------------------------
#
#  ONE-TIME CONDA ENV SETUP (run these on a login node, not in this script):
#
#      module load miniconda
#      conda create -y -n molcircuits python=3.11
#      conda activate molcircuits
#      # CUDA 12.x wheels; check the driver with `nvidia-smi` on a GPU node
#      pip install torch --index-url https://download.pytorch.org/whl/cu121
#      cd /projectnb/<PROJECT>/small-molecule-circuts
#      pip install -e ".[dev,logging]"
#      python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
#
#  Do NOT put a large conda env or HF cache in your home directory -- the SCC
#  home quota is 10 GB. Keep both under /projectnb/<PROJECT>/.
# ============================================================================

#$ -P <PROJECT>                    # <-- SET THIS: your SCC project name
#$ -N clt_chemberta                # job name
#$ -l h_rt=24:00:00                # wall clock limit (hh:mm:ss)
#$ -l gpus=1                       # number of GPUs
#$ -l gpu_c=7.0                    # minimum GPU compute capability
#$ -l gpu_memory=32G               # minimum GPU memory
#$ -pe omp 4                       # CPU cores (data loading / tokenization)
#$ -j y                            # merge stderr into stdout
#$ -o logs/$JOB_NAME.$JOB_ID.log   # log file (logs/ must exist -- it does)
#$ -m ea                           # mail on end + abort
## -M your_bu_login@bu.edu         # uncomment and set to override the mail target

# ---------------------------------------------------------------------------
# Array-job variant for sweeping hyperparameters
# ---------------------------------------------------------------------------
# Uncomment the #$ -t line below (and the SWEEP block further down) to run a
# sweep. SGE sets $SGE_TASK_ID to 1..N for each task. Keep -o pointing at
# $JOB_NAME.$JOB_ID so each task gets its own log via $TASK_ID:
#
#   #$ -t 1-6
#   #$ -o logs/$JOB_NAME.$JOB_ID.$TASK_ID.log
#
# and submit the same way: qsub scripts/qsub_train_clt.sh
# Limit concurrent tasks with -tc:  #$ -tc 3

set -euo pipefail

# ---------------------------------------------------------------------------
# EDIT: where the repo lives and which config to run
# ---------------------------------------------------------------------------
REPO_DIR="/projectnb/<PROJECT>/small-molecule-circuts"
CONDA_ENV="molcircuits"
CONFIG="configs/chemberta_clt.yaml"
EXTRA_OVERRIDES=()        # e.g. (--override train.steps=100000)

# Anything you type after the script name on the qsub command line is appended
# to the override list, so one-off experiments need no edit to this file:
#   qsub scripts/qsub_train_clt.sh --override train.weight_decay=0
EXTRA_OVERRIDES+=("$@")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
module load miniconda
module load cuda/12.2

# `conda activate` needs the shell hook under a non-interactive SGE job.
if ! conda activate "${CONDA_ENV}" 2>/dev/null; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
fi

cd "${REPO_DIR}"
mkdir -p logs out

# Keep HuggingFace caches off the 10 GB home quota.
export HF_HOME="${REPO_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${NSLOTS:-4}"
mkdir -p "${HF_HOME}"

# ---------------------------------------------------------------------------
# SWEEP block -- only used when the "#$ -t 1-N" directive above is enabled.
# Each array task picks one (k, expansion_factor) combination.
# ---------------------------------------------------------------------------
if [[ -n "${SGE_TASK_ID:-}" && "${SGE_TASK_ID}" != "undefined" ]]; then
  KS=(8 16 32 8 16 32)
  EXPANSIONS=(10 10 10 20 20 20)
  IDX=$((SGE_TASK_ID - 1))
  K="${KS[$IDX]}"
  EF="${EXPANSIONS[$IDX]}"
  EXTRA_OVERRIDES+=(--override "clt.k=${K}")
  EXTRA_OVERRIDES+=(--override "clt.expansion_factor=${EF}")
  EXTRA_OVERRIDES+=(--override "train.out_dir=out/clt_chemberta_k${K}_x${EF}")
  echo "[sweep] task ${SGE_TASK_ID}: k=${K} expansion=${EF}"
fi

# ---------------------------------------------------------------------------
# Provenance -- cheap and saves hours when comparing runs later.
# ---------------------------------------------------------------------------
echo "================================================================"
echo "job        : ${JOB_NAME:-local} (${JOB_ID:-none}) task ${SGE_TASK_ID:-n/a}"
echo "host       : $(hostname)"
echo "started    : $(date)"
echo "config     : ${CONFIG}"
echo "overrides  : ${EXTRA_OVERRIDES[*]+${EXTRA_OVERRIDES[*]}}"
echo "git commit : $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
echo "python     : $(which python)"
nvidia-smi || true
echo "================================================================"

# ---------------------------------------------------------------------------
# Train. --resume auto picks up out_dir/latest.pt if the job was requeued.
# ---------------------------------------------------------------------------
python scripts/train_clt.py \
  --config "${CONFIG}" \
  --resume auto \
  ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"}

echo "finished   : $(date)"
