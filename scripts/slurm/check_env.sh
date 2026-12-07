#!/bin/bash
# Check that the cluster environment is ready for real runs. Run it after setup_env.sh (and
# download_models.sh for the models you will run).
#     sbatch scripts/slurm/check_env.sh [model...]       (from the repo root)
# Models are configs/models/<model>.yaml names (default: qwen2_5_vl_3b qwen2_5_vl_7b).
# Checks: GPU + driver, uv, torch sees the GPU (bf16 too) and is the TORCH_CUDA_INDEX build when
# .env sets one, each model is cached at its pinned revision (all weight files present, its
# processor loads offline and passes the config's image checks), dataset files and images are
# present, tests pass, and an end-to-end smoke run (the FIRST model, 2 pilot pairs, tf + fc)
# produces parsed answers. Put a model that fits this GPU first.
# Output: logs/check_env-<jobid>.out, ending in ALL CHECKS PASSED or FAILED: <names>.
#
# Cluster-specific options (partition, account, QOS, GPU type) are NOT set here: pass them to
# sbatch, e.g. QCRI:  sbatch -p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1 <script>
#              Kuma:  sbatch -p <h100 partition> -A <account> [-q <qos>] <script>
# (see README "Running on a Slurm cluster"; `sinfo -s` and `sacctmgr show assoc user=$USER`
# list what you may use).
#
#SBATCH --job-name=check_env
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1        # keep the environment setup_env.sh made (and its torch swap, if any)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

MODELS=(qwen2_5_vl_3b qwen2_5_vl_7b)
if [ $# -gt 0 ]; then MODELS=("$@"); fi
SMOKE_MODEL=${MODELS[0]}

failed=()
section() { echo; echo "=== $1 ==="; }
check() {  # check <name> <command...>: run it, remember failures, keep going
    local name=$1; shift
    if "$@"; then echo "--> $name: ok"; else echo "--> $name: FAILED"; failed+=("$name"); fi
}

section "job"
echo "host:      $(hostname)"
echo "job:       ${SLURM_JOB_ID:-none} on ${SLURM_JOB_PARTITION:-?}, gpus ${CUDA_VISIBLE_DEVICES:-unset}"
echo "repo:      $(pwd) @ $(git rev-parse --short HEAD 2>/dev/null) ($(git branch --show-current 2>/dev/null))"
echo "HF_HOME:   ${HF_HOME:-unset (~/.cache/huggingface)}"
echo "models:    ${MODELS[*]} (smoke run: $SMOKE_MODEL)"
echo "started:   $(date '+%Y-%m-%d %H:%M:%S %Z')"

section "GPU and driver"
check nvidia-smi nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

section "uv"
check uv uv --version

section "torch"
check torch-cuda uv run --extra hf python - <<'PY'
import os
import sys
import torch
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
ok = torch.cuda.is_available()
print("cuda available:", ok, "| devices:", torch.cuda.device_count())
if not ok:
    sys.exit(1)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, compute {p.major}.{p.minor}")
print("bf16 supported:", torch.cuda.is_bf16_supported())
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", bool(torch.isfinite((x @ x).float().sum())))
index = os.environ.get("TORCH_CUDA_INDEX")  # e.g. cu128 -> CUDA 12.8
if index:
    want = f"{index[2:-1]}.{index[-1]}"
    if torch.version.cuda != want:
        print(f"torch is built for CUDA {torch.version.cuda}, TORCH_CUDA_INDEX={index} wants "
              f"{want}: rerun setup_env.sh")
        sys.exit(1)
PY

section "models cached at their pinned revisions (cache only, no download)"
check weights env HF_HUB_OFFLINE=1 uv run --extra hf python - "${MODELS[@]}" <<'PY'
import json
import os
import sys
import warnings

import yaml
from huggingface_hub import snapshot_download

warnings.filterwarnings("ignore")
from transformers import AutoProcessor  # noqa: E402

from benchmark.backends import hf  # noqa: E402

ALLOW = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]  # as download_models.sh
bad = 0
for name in sys.argv[1:]:
    try:
        cfg = yaml.safe_load(open(f"configs/models/{name}.yaml"))
        path = snapshot_download(cfg["model_id"], revision=cfg["revision"], local_files_only=True,
                                 allow_patterns=ALLOW)
        index = os.path.join(path, "model.safetensors.index.json")
        shards = (sorted(set(json.load(open(index))["weight_map"].values()))
                  if os.path.exists(index) else ["model.safetensors"])
        missing = [s for s in shards if not os.path.exists(os.path.join(path, s))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(shards)} weight files missing")
        proc = AutoProcessor.from_pretrained(path, **(cfg.get("processor_kwargs") or {}))
        hf.check_image_processor(proc.image_processor, cfg.get("expect_image_processor"))
        got = hf.check_visual_tokens(proc, hf.image_token_id(proc, cfg.get("visual_token")),
                                     cfg.get("expect_visual_tokens"))
        print(f"{name}: ok, {cfg['revision'][:10]}, {len(shards)} weight files, "
              f"probe tokens {got}")
    except Exception as e:
        print(f"{name}: NOT ready ({type(e).__name__}: {str(e)[:200]}); "
              f"run download_models.sh {name}")
        bad += 1
sys.exit(1 if bad else 0)
PY

section "dataset and images"
check data uv run python - <<'PY'
import collections, json, os, sys
bad = 0
for f in ["data/final/pairs_pilot.jsonl", "data/final/pairs.jsonl"]:
    if not os.path.exists(f):
        print(f"{f}: missing"); bad += 1; continue
    rs = [json.loads(line) for line in open(f)]
    missing = [r[f"image_{s}"] for r in rs for s in "AB" if not os.path.exists(r[f"image_{s}"])]
    print(f"{f}: {len(rs)} pairs, {sum(r['in_unanimous_set'] for r in rs)} unanimous, "
          f"{dict(collections.Counter(r['set'] for r in rs))}, missing images: {len(missing)}")
    if missing:
        print("  e.g.", missing[:3]); bad += 1
sys.exit(bad)
PY

section "tests"
check pytest uv run --extra hf pytest -q

section "smoke run ($SMOKE_MODEL, 2 pilot pairs, tf + fc)"
# A fresh run_id per job, so the run is never answered from an earlier job's cache.
smoke_id="check_env_smoke_${SLURM_JOB_ID:-$$}"
smoke_cfg="${TMPDIR:-/tmp}/${smoke_id}.yaml"
cat > "$smoke_cfg" <<YAML
run_id: $smoke_id
dataset: data/final/pairs_pilot.jsonl
subset: all
max_pairs: 2
models: [$SMOKE_MODEL]
conditions:
  tf: [tf_v1]
  fc: [fc_v1]
YAML
check smoke-run uv run --extra hf python scripts/run_experiment.py "$smoke_cfg"
check smoke-answers uv run python - "results/$smoke_id" <<'PY'
import json, sys
run_dir = sys.argv[1]
rows = [json.loads(line) for line in open(f"{run_dir}/results.jsonl")]
for r in rows[-16:]:
    print(f"  {r['item_id']:40s} raw={r['raw_output']!r:12s} parsed={r['parsed']} "
          f"visual_tokens={r.get('n_visual_tokens')}")
errors = [r for r in rows if r.get("error")]
unparsed = [r for r in rows if r["parsed"] == "X"]
print(f"{len(rows)} results, {len(errors)} errors, {len(unparsed)} unparseable")
sys.exit(1 if errors or len(unparsed) > len(rows) // 4 else 0)
PY

section "network (information only)"
echo "huggingface.co -> $(curl -s -m 5 -o /dev/null -w '%{http_code}' https://huggingface.co)"

section "summary"
echo "finished: $(date '+%Y-%m-%d %H:%M:%S %Z')"
if [ ${#failed[@]} -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "FAILED: ${failed[*]}"; exit 1; fi
