#!/bin/bash
# Download model weights at the revisions pinned in configs/models/<model>.yaml into HF_HOME.
# No GPU needed. From the repo root, after setup_env.sh:
#     sbatch [-p <partition>] scripts/slurm/download_models.sh <model...>   # as a job
#     bash scripts/slurm/download_models.sh <model...>                     # or where allowed
# Gated models (google/gemma-*) need HF_TOKEN in .env, from an account that accepted the
# license; huggingface_hub reads it from the environment. The token is never printed.
# Only the files transformers loads are fetched (safetensors, json, tokenizer, chat template).
# Output: logs/download_models-<jobid>.out. Already-downloaded files are skipped.
#
#SBATCH --job-name=download_models
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1        # keep the environment setup_env.sh made (and its torch swap, if any)
set +x                     # never echo commands (the token is in the environment)
if [ -f .env ]; then set -a; . ./.env; set +a; fi
[ $# -gt 0 ] || { echo "usage: download_models.sh <model...>"; exit 2; }

echo "HF_HOME: ${HF_HOME:-unset (~/.cache/huggingface)} | HF_TOKEN set: $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
uv run --frozen --extra hf python - "$@" <<'PY'
import os
import sys

import yaml
from huggingface_hub import snapshot_download

# what transformers loads (weights, configs, tokenizer, chat template); not ONNX/GGUF copies,
# example media or *.bin duplicates some repos also hold
ALLOW = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
failed = []
for name in sys.argv[1:]:
    path = f"configs/models/{name}.yaml"
    if not os.path.exists(path):
        print(f"{name}: no {path}"); failed.append(name); continue
    cfg = yaml.safe_load(open(path))
    repo, rev = cfg["model_id"], cfg["revision"]
    print(f"--- {name}: {repo} @ {rev}", flush=True)
    try:
        local = snapshot_download(repo, revision=rev, allow_patterns=ALLOW)
        print(f"{name}: ok -> {local}", flush=True)
    except Exception as e:  # message only: it never contains the token
        print(f"{name}: FAILED ({type(e).__name__}: {str(e).splitlines()[0][:200]})")
        failed.append(name)
print("FAILED: " + " ".join(failed) if failed else "ALL DOWNLOADED")
sys.exit(1 if failed else 0)
PY
