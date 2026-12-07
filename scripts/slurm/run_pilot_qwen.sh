#!/bin/bash
# Run the core grid on the 47 pilot pairs (data/final/pairs_pilot.jsonl) for the Qwen models, one after another on the SAME GPU
# (one job, one GPU). Each model has its own run_id: configs/experiments/pilot_full_<model>.yaml.
#
# Submit from the repo root, after setup_env.sh and check_env.sh:
#     sbatch scripts/slurm/run_pilot_qwen.sh                   # all models in MODELS below, in order
#     sbatch scripts/slurm/run_pilot_qwen.sh qwen2_5_vl_7b     # only the models you name
# Each model runs in its own process, so its GPU memory is freed before the next one loads.
# The runner is resumable: if the job dies or hits the time limit, resubmit the same command;
# finished items are skipped. A failing model is reported and the next one still runs.
# Results: results/<run_id>/, run_id from the config (report files are written there at the end
# of each model).
#
# Cluster-specific options (partition, account, QOS, GPU type) are NOT set here: pass them to
# sbatch, e.g. QCRI:  sbatch -p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1 <script>
#              Kuma:  sbatch -p <h100 partition> -A <account> [-q <qos>] <script>
# (see README "Running on a Slurm cluster"; `sinfo -s` and `sacctmgr show assoc user=$USER`
# list what you may use).
#
#SBATCH --job-name=pilot_qwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1        # keep the environment setup_env.sh made (and its torch swap, if any)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

MODELS=(qwen2_5_vl_3b qwen2_5_vl_7b)          # default order: small first
if [ $# -gt 0 ]; then MODELS=("$@"); fi

# Use the downloaded weights only if this node cannot reach the Hub.
if ! curl -s -m 5 -o /dev/null https://huggingface.co; then export HF_HUB_OFFLINE=1; fi

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES:-?} | models: ${MODELS[*]}"
echo "offline=${HF_HUB_OFFLINE:-0} | repo @ $(git rev-parse --short HEAD) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

failed=()
for MODEL in "${MODELS[@]}"; do
    CONFIG=configs/experiments/pilot_full_${MODEL}.yaml
    echo; echo "=== $MODEL ($CONFIG) started $(date '+%H:%M:%S')"
    if [ ! -f "$CONFIG" ]; then echo "no such config: $CONFIG"; failed+=("$MODEL"); continue; fi
    RUN_ID=$(uv run --frozen python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["run_id"])' "$CONFIG")
    if uv run --frozen --extra hf python scripts/run_experiment.py "$CONFIG" \
       && uv run --frozen python scripts/make_report.py "results/$RUN_ID" \
       && uv run --frozen python scripts/make_report.py "results/$RUN_ID" --subset unanimous; then
        echo "=== $MODEL done $(date '+%H:%M:%S')"
    else
        echo "=== $MODEL FAILED (see above); continuing"; failed+=("$MODEL")
    fi
done

echo; echo "finished $(date)"
if [ ${#failed[@]} -gt 0 ]; then echo "FAILED: ${failed[*]}"; exit 1; fi
echo "ALL MODELS DONE"
