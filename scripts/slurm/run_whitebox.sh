#!/bin/bash
# Step 3 white-box run (AtP + activation patching) for one config on one GPU.
# Same conventions as run_full.sh: submit from the repo root after setup_env.sh and
# download_models.sh <model>; partition/account/memory come from the sbatch command line.
#
#     sbatch -p l40s --mem-per-cpu=5800M scripts/slurm/run_whitebox.sh \
#            configs/whitebox/gemma3_12b_manual.yaml                         # Kuma
#     sbatch -p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1 --mem=64G \
#            scripts/slurm/run_whitebox.sh configs/whitebox/gemma3_12b_step2.yaml   # QCRI
#
# Extra arguments go to scripts/run_whitebox.py (e.g. --resume, --max-examples 2).
# The environment needs matplotlib and accelerate, which setup_env.sh does not install.
# Once, on the login node, after setup_env.sh (a `uv sync` would undo setup_env's torch swap):
#     uv pip install "matplotlib==3.11.2" accelerate
# Rerun it after every setup_env.sh (its `uv sync` removes packages it did not ask for).
# Results: results/whitebox/<run_id>/; an existing run_id is refused unless --resume.
#
#SBATCH --job-name=whitebox
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1        # keep the environment setup_env.sh made (and its torch swap, if any)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

CONFIG=${1:?usage: run_whitebox.sh <configs/whitebox/name.yaml> [run_whitebox.py options]}
shift
if [ ! -f "$CONFIG" ]; then echo "no such config: $CONFIG"; exit 2; fi

# Use the downloaded weights only if this node cannot reach the Hub.
if ! curl -s -m 5 -o /dev/null https://huggingface.co; then export HF_HUB_OFFLINE=1; fi

echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | gpus ${CUDA_VISIBLE_DEVICES:-?} | $CONFIG $*"
echo "offline=${HF_HUB_OFFLINE:-0} | repo @ $(git rev-parse --short HEAD) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# fail early, with the real error
command -v uv >/dev/null || { echo "ERROR: uv is not installed on this node: install it in" \
    "~/.local/bin (curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 2; }
uv run --frozen --extra hf python -c "import accelerate, matplotlib" || { echo \
    "ERROR: see above; if a package is missing: uv pip install --python <env>/bin/python" \
    "accelerate matplotlib==3.11.2"; exit 2; }
uv run --frozen --extra hf python scripts/run_whitebox.py "$CONFIG" "$@"
status=$?
echo "finished $(date) with status $status"
nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true
exit $status
