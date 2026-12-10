#!/bin/bash
# Run the core grid for ONE model on its GPU(s) (one by default; --gres=gpu:N for a model whose
# config says device_map: auto), then write its reports (all pairs and the
# unanimous subset). Config: configs/experiments/pilot_full_<model>.yaml (pilot) or
# full_<model>.yaml (full); the run_id is read from it.
#
# Usually submitted by queue_models.sh, which adds the partition, GPU, CPUs, memory and time
# for the model and cluster. By hand, from the repo root, after setup_env.sh, download_models.sh
# and check_env.sh:
#     sbatch <cluster options> --cpus-per-task=6 --mem-per-cpu=5800M -t 04:00:00 \
#            scripts/slurm/run_full.sh qwen3_vl_8b pilot
# No memory is set here (clusters differ: Kuma wants --mem-per-cpu, at most 5800M), so always
# pass one. The runner is resumable: resubmit the same command after a crash or time-out and
# finished items are skipped. Results: results/<run_id>/.
#
#SBATCH --job-name=run_full
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1        # keep the environment setup_env.sh made (and its torch swap, if any)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

MODEL=${1:?usage: run_full.sh <model> [pilot|full]}
SPLIT=${2:-full}
case "$SPLIT" in
    pilot) CONFIG=configs/experiments/pilot_full_${MODEL}.yaml ;;
    full)  CONFIG=configs/experiments/full_${MODEL}.yaml ;;
    *)     echo "split must be pilot or full, got '$SPLIT'"; exit 2 ;;
esac
if [ ! -f "$CONFIG" ]; then echo "no such config: $CONFIG"; exit 2; fi

# Use the downloaded weights only if this node cannot reach the Hub.
if ! curl -s -m 5 -o /dev/null https://huggingface.co; then export HF_HUB_OFFLINE=1; fi

RUN_ID=$(uv run --frozen python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["run_id"])' "$CONFIG")
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | gpus ${CUDA_VISIBLE_DEVICES:-?} | $MODEL $SPLIT -> results/$RUN_ID"
echo "offline=${HF_HUB_OFFLINE:-0} | repo @ $(git rev-parse --short HEAD) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

uv run --frozen --extra hf python scripts/run_experiment.py "$CONFIG" \
    && uv run --frozen python scripts/make_report.py "results/$RUN_ID" \
    && uv run --frozen python scripts/make_report.py "results/$RUN_ID" --subset unanimous
status=$?
echo "finished $(date) with status $status"
nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true
exit $status
