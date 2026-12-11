#!/bin/bash
# Submit one run_whitebox.sh job per model (its own job, its own GPU) and print the job ids.
#
#     bash scripts/slurm/queue_whitebox.sh <kuma|qcri> <config> <model...|all>
#
# <config>  configs/whitebox/all_models_manual.yaml, all_models_step2.yaml, full_blur.yaml,
#           full_atp.yaml...
# WB_TIME=HH:MM:SS before the command overrides the time limit (all_pairs and full runs: 24 h).
# WB_SHARDS=4 before the command splits each model's run over 4 jobs (4 GPUs, about 4x faster).
# WB_TEST=1 before the command runs only a few examples spread over the selection (30 minutes at
# most); the real run afterwards keeps them.
# <model>   configs/models name; "all" = every model of RESOURCES that fits that cluster
# Run it on the login node from the repo root; it only calls sbatch. Cluster options are those of
# queue_models.sh, plus KUMA_SBATCH_ARGS / QCRI_SBATCH_ARGS from .env.

set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# model            clusters   cpus mem  time (estimates, not yet measured)
RESOURCES="
qwen2_5_vl_3b      kuma,qcri  4    32G  04:00:00
qwen2_5_vl_7b      kuma,qcri  6    48G  06:00:00
qwen3_vl_2b        kuma,qcri  4    32G  04:00:00
qwen3_vl_4b        kuma,qcri  4    32G  04:00:00
qwen3_vl_8b        kuma,qcri  6    48G  06:00:00
gemma3_4b          kuma,qcri  4    32G  04:00:00
gemma3_12b         kuma,qcri  6    48G  06:00:00
internvl3_5_8b     kuma,qcri  6    48G  06:00:00
internvl3_5_14b    kuma,qcri  8    64G  08:00:00
qwen2_5_vl_32b     qcri       8    96G  08:00:00
qwen3_vl_32b       qcri       8    96G  08:00:00
qwen3_vl_30b_a3b   qcri       8    96G  08:00:00
"
[ $# -ge 3 ] || { sed -n '2,10p' "$0"; exit 2; }
CLUSTER=$1; CONFIG=$2; shift 2
case "$CLUSTER" in
    kuma) CARGS="-p l40s --gres=gpu:1"; extra="${KUMA_SBATCH_ARGS:-}" ;;
    qcri) CARGS="-p gpu-A100 -A a100 -q a100_qos --gres=gpu:A100_80GB:1"
          extra="${QCRI_SBATCH_ARGS:-}" ;;
    *) echo "unknown cluster '$CLUSTER' (kuma or qcri)"; exit 2 ;;
esac
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG"; exit 2; }
MODELS=("$@")
if [ "$1" = all ]; then
    mapfile -t MODELS < <(echo "$RESOURCES" | awk -v c="$CLUSTER" '$2 ~ c {print $1}')
fi
mkdir -p logs
for MODEL in "${MODELS[@]}"; do
    spec=$(echo "$RESOURCES" | awk -v m="$MODEL" '$1 == m')
    if [ -z "$spec" ]; then echo "$MODEL: not in RESOURCES (add a row); skipped"; continue; fi
    read -r _ clusters cpus mem time <<<"$spec"
    if [[ ",$clusters," != *",$CLUSTER,"* ]]; then
        echo "$MODEL: does not fit on one GPU of $CLUSTER (allowed: $clusters); skipped"; continue
    fi
    if [[ "$CONFIG" == *all_pairs* || "$CONFIG" == */full_* ]]; then time=24:00:00; fi
    test=""
    if [ -n "${WB_TEST:-}" ]; then time=00:30:00; test="--shard 1/35"; fi
    time=${WB_TIME:-$time}
    if [ "$CLUSTER" = kuma ]; then memopt="--mem-per-cpu=5800M"; else memopt="--mem=$mem"; fi
    n=${WB_SHARDS:-1}
    for i in $(seq 1 "$n"); do
        # shellcheck disable=SC2086  # option strings are meant to split into words
        part="--shard $i/$n"; [ -n "$test" ] && part=$test
        jobid=$(sbatch --parsable $CARGS $extra --job-name="whitebox_$MODEL" \
            --cpus-per-task="$cpus" $memopt --time="$time" scripts/slurm/run_whitebox.sh \
            "$CONFIG" --model "$MODEL" --resume $part)
        echo "$jobid  whitebox_$MODEL  $(basename "$CONFIG" .yaml) ${part#--}  ($CLUSTER, 1 GPU, $cpus CPUs, time $time)"
    done
done
