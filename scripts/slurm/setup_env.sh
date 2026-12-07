#!/bin/bash
# Create the project environment on the cluster (same package versions as the Mac, from uv.lock)
# and download the model weights, then check that torch sees a GPU.
#
# Submit it as a job from the repo root if compute nodes have internet:
#     sbatch scripts/slurm/setup_env.sh
# otherwise run it on a login node (bash scripts/slurm/setup_env.sh): the GPU check then just
# reports no GPU, and check_env.sh tests the GPU later.
#
# Settings, in .env (read by every script here):
#   HF_HOME=<large disk>/hf_cache   model weights are 7-16 GB each; home quotas are small
#   TORCH_CUDA_INDEX=cu128          only if the driver is too old for uv.lock's torch (check
#                                   `nvidia-smi`: "CUDA Version" < the torch build's CUDA). Then
#                                   torch/torchvision are swapped for that index's build
#                                   (TORCH_VERSION / TORCHVISION_VERSION, default 2.11.0 / 0.26.0,
#                                   the newest cu128 builds). Needed on the QCRI cluster.
#
# Cluster-specific options (partition, account, QOS, GPU type) are NOT set here: pass them to
# sbatch, e.g. QCRI:  sbatch -p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1 <script>
#              Kuma:  sbatch -p <h100 partition> -A <account> [-q <qos>] <script>
# (see README "Running on a Slurm cluster"; `sinfo -s` and `sacctmgr show assoc user=$USER`
# list what you may use).
#
#SBATCH --job-name=setup_env
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
if [ -f .env ]; then set -a; . ./.env; set +a; fi

MODELS=(
  "Qwen/Qwen2.5-VL-3B-Instruct 66285546d2b821cf421d4f5eb2576359d3770cd3"
  "Qwen/Qwen2.5-VL-7B-Instruct cc594898137f460bfe9f0759e9844b3ce807cfb5"
)

echo "=== uv"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "=== environment (exact versions from uv.lock; uv also fetches Python 3.11)"
uv sync --frozen --extra hf --extra build
# From here on `uv run` must not re-sync: it would undo the torch swap below (the job scripts
# also set UV_NO_SYNC=1, so rerun this script after pulling a changed uv.lock).
export UV_NO_SYNC=1
if [ -n "${TORCH_CUDA_INDEX:-}" ]; then
    tv="${TORCH_VERSION:-2.11.0}"; tvv="${TORCHVISION_VERSION:-0.26.0}"
    echo "=== torch swap: torch $tv + torchvision $tvv from the $TORCH_CUDA_INDEX index"
    uv pip install --reinstall "torch==$tv" "torchvision==$tvv" \
        --index-url "https://download.pytorch.org/whl/$TORCH_CUDA_INDEX"
else
    echo "=== torch from uv.lock (set TORCH_CUDA_INDEX in .env if the driver is too old)"
fi

echo "=== model weights -> ${HF_HOME:-$HOME/.cache/huggingface}"
for entry in "${MODELS[@]}"; do
    read -r repo rev <<<"$entry"
    echo "--- $repo @ $rev"
    uv run --frozen --extra hf python - "$repo" "$rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
path = snapshot_download(repo, revision=rev)
print("downloaded to", path)
print("resolved commit:", path.rstrip("/").split("/")[-1], "<- pin this as `revision` in the model yaml")
PY
done

echo "=== torch + GPU (skipped if this node has no GPU, e.g. the login node)"
uv run --frozen --extra hf python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda build", torch.version.cuda,
      "| cuda available:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
PY

echo "=== tests"
uv run --frozen --extra hf pytest -q

echo "DONE. Next: sbatch scripts/slurm/check_env.sh, then run_pilot_qwen.sh"
