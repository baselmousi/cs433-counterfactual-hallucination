#!/bin/bash
# Submit one run_full.sh job per model (its own job, its own GPU or GPUs) and print the job ids.
#
#     bash scripts/slurm/queue_models.sh <kuma|qcri> [--split SPLIT] [--time HH:MM:SS] [--after JOBID] [--dry-run] <model...>
#
# --split   pilot (configs/experiments/pilot_full_<model>.yaml), or full (default) or another
#           split such as tf_v0_512 (configs/experiments/<split>_<model>.yaml)
# --time    time limit for every job, instead of RESOURCES (which has pilot and full only;
#           other splits default to the full column)
# --after   start only after job JOBID finished OK (e.g. the download_models.sh job)
# --dry-run print the sbatch commands instead of submitting them
# Run it on the login node from the repo root; it only calls sbatch.
#
# Cluster options come from cluster_args below plus, if set in .env, KUMA_SBATCH_ARGS or
# QCRI_SBATCH_ARGS (e.g. KUMA_SBATCH_ARGS="-A <account> -q normal"). Per-model CPUs, memory
# and time come from RESOURCES. Time limits are about 2.5x estimates scaled from the Qwen2.5
# A100 pilot runs (940 items in 8-9 min for 3B/7B at full resolution); the runner is resumable,
# so a job that times out can simply be resubmitted.

set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# cluster -> sbatch options (GPUs and memory are added per model below)
cluster_args() {
    case "$1" in
        kuma) echo "-p l40s" ;;                       # L40S 46 GB
        qcri) echo "-p gpu-A100 -A a100 -q a100_qos" ;; # A100 80 GB
        *) return 1 ;;
    esac
}

# cluster -> --gres GPU type (the count is added per model)
gpu_type() {
    case "$1" in
        kuma) echo "gpu" ;;
        qcri) echo "gpu:A100_80GB" ;;
    esac
}

# One row per model: the clusters it fits on, as <cluster> (one GPU) or <cluster>:<n> (n GPUs,
# the model's layers split over them: its config must say device_map: auto), CPUs, total memory
# (QCRI; Kuma uses CPUs x 5800M, its per-CPU maximum), time limit for the pilot and for the
# full dataset.
# Weights load straight onto the GPU, so the CPU RAM need is small.
RESOURCES="
# model            clusters   cpus mem  pilot    full
qwen2_5_vl_3b      kuma,qcri  4    32G  00:45:00 02:00:00
qwen2_5_vl_7b      kuma,qcri  6    48G  01:00:00 03:00:00
qwen2_5_vl_32b     kuma:2,qcri 8    96G  02:00:00 10:00:00
qwen3_vl_2b        kuma,qcri  4    32G  00:45:00 02:00:00
qwen3_vl_4b        kuma,qcri  4    32G  01:00:00 03:00:00
qwen3_vl_8b        kuma,qcri  6    48G  01:00:00 04:00:00
qwen3_vl_32b       kuma:2,qcri 8    96G  02:00:00 10:00:00
qwen3_vl_30b_a3b   kuma:2,qcri 8    96G  02:00:00 08:00:00
internvl3_5_8b     kuma,qcri  6    48G  01:00:00 04:00:00
internvl3_5_14b    kuma,qcri  8    64G  01:30:00 06:00:00
gemma3_4b          kuma,qcri  4    32G  00:45:00 03:00:00
gemma3_12b         kuma,qcri  6    48G  01:00:00 04:00:00
gemma3_27b         kuma:2,qcri 8    80G  02:00:00 08:00:00
"

usage() { sed -n '2,18p' "$0"; exit 2; }
[ $# -ge 2 ] || usage
CLUSTER=$1; shift
CARGS=$(cluster_args "$CLUSTER") || { echo "unknown cluster '$CLUSTER' (kuma or qcri)"; exit 2; }
SPLIT=full; TIME=""; AFTER=""; DRY=0; MODELS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --split) SPLIT=$2; shift 2 ;;
        --time) TIME=$2; shift 2 ;;
        --after) AFTER=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage ;;
        *) MODELS+=("$1"); shift ;;
    esac
done
[[ "$SPLIT" =~ ^[a-z0-9_]+$ ]] || { echo "--split must be a config prefix such as pilot, full or tf_v0_512"; exit 2; }
[ -z "$TIME" ] || [[ "$TIME" =~ ^([0-9]+-)?[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "--time must be HH:MM:SS"; exit 2; }
[ ${#MODELS[@]} -gt 0 ] || usage

extra_var="$(echo "$CLUSTER" | tr a-z A-Z)_SBATCH_ARGS"
extra="${!extra_var:-}"
mkdir -p logs
for MODEL in "${MODELS[@]}"; do
    spec=$(echo "$RESOURCES" | awk -v m="$MODEL" '$1 == m')
    if [ -z "$spec" ]; then echo "$MODEL: not in RESOURCES (add a row); skipped"; continue; fi
    read -r _ clusters cpus mem t_pilot t_full <<<"$spec"
    ngpu=""
    for entry in ${clusters//,/ }; do
        if [ "${entry%%:*}" = "$CLUSTER" ]; then
            ngpu=1; [[ "$entry" == *:* ]] && ngpu=${entry#*:}
        fi
    done
    if [ -z "$ngpu" ]; then
        echo "$MODEL: does not fit on $CLUSTER (allowed: $clusters); skipped"; continue
    fi
    prefix=$([ "$SPLIT" = pilot ] && echo pilot_full || echo "$SPLIT")
    if [ ! -f "configs/experiments/${prefix}_${MODEL}.yaml" ]; then
        echo "$MODEL: no configs/experiments/${prefix}_${MODEL}.yaml; skipped"; continue
    fi
    time=$([ "$SPLIT" = pilot ] && echo "$t_pilot" || echo "$t_full")
    [ -n "$TIME" ] && time=$TIME
    if [ "$CLUSTER" = kuma ]; then memopt="--mem-per-cpu=5800M"; else memopt="--mem=$mem"; fi
    dep=""; [ -n "$AFTER" ] && dep="--dependency=afterok:$AFTER"
    gres="--gres=$(gpu_type "$CLUSTER"):$ngpu"
    # shellcheck disable=SC2086  # option strings are meant to split into words
    cmd=(sbatch --parsable $CARGS $gres $extra $dep
        --job-name="${SPLIT}_${MODEL}" --cpus-per-task="$cpus" $memopt --time="$time"
        scripts/slurm/run_full.sh "$MODEL" "$SPLIT")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; continue; fi
    jobid=$("${cmd[@]}")
    echo "$jobid  ${SPLIT}_${MODEL}  ($CLUSTER, $ngpu GPU, $cpus CPUs, time $time) -> logs/${SPLIT}_${MODEL}-${jobid}.out"
done
