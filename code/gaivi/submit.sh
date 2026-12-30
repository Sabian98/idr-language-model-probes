#!/bin/bash
# GPU jobs, one per line of jobs.tsv (8 jobs); per-job logic in code/task.sh. Run check_cache.sh, setup_env.sh and prefetch.py first (README).
#   bash submit.sh test     first job only, on the first 200 sequences, output in $OUT/test
#   bash submit.sh          all 8 jobs
#   bash submit.sh 5-8      only these lines (finished outputs are skipped)
# Output: /data/$USER/plm_embed (OUT_ROOT to change), logs in $OUT/logs.
set -eo pipefail
HERE="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
OUT="${OUT_ROOT:-/data/$USER/plm_embed}"
[ -f "$HERE/.env_name" ] || { echo "run setup_env.sh first"; exit 1; }
mkdir -p "$OUT/logs"
N=$(grep -c . "$HERE/jobs.tsv")
ARG="${1:-1-$N}"; LIMIT=0; DEST="$OUT"; ARRAY="$ARG"
if [ "$ARG" = test ]; then ARRAY=1; LIMIT=200; DEST="$OUT/test"; mkdir -p "$DEST"; fi
sbatch --job-name=plm_embed --array="$ARRAY" --cpus-per-task=4 --gres=gpu:1 --mem=32G --time=06:00:00 \
    --exclude=GPU4,GPU6,GPU8 --output="$OUT/logs/job_%a.out" --error="$OUT/logs/job_%a.err" \
    --wrap="bash $HERE/code/task.sh $HERE $DEST $LIMIT"
echo "submitted array $ARRAY of $N jobs; output in $DEST"
