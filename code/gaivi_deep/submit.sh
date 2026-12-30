#!/bin/bash
# GPU jobs, one per line of jobs.tsv (7 jobs); per-job logic in code/task.sh. Run setup_env.sh first (README).
#   bash submit.sh test     first job only, on the first 200 regions, 40 terms, 5 epochs, one seed, output in $OUT/test
#   bash submit.sh          all 7 jobs
#   bash submit.sh 5-6      only these lines (finished outputs and finished folds are skipped)
# Output: /data/$USER/plm_deep (OUT_ROOT to change), logs in $OUT/logs.
set -eo pipefail
HERE="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
OUT="${OUT_ROOT:-/data/$USER/plm_deep}"
[ -f "$HERE/.env_name" ] || { echo "run setup_env.sh first"; exit 1; }
mkdir -p "$OUT/logs"
N=$(grep -c . "$HERE/jobs.tsv")
ARG="${1:-1-$N}"; LIMIT=0; DEST="$OUT"; ARRAY="$ARG"
if [ "$ARG" = test ]; then ARRAY=1; LIMIT=200; DEST="$OUT/test"; mkdir -p "$DEST"; fi
sbatch --job-name=plm_deep --array="$ARRAY" --cpus-per-task=4 --gres=gpu:1 --mem=48G --time=12:00:00 \
    --exclude=GPU4,GPU6,GPU8 --output="$OUT/logs/job_%a.out" --error="$OUT/logs/job_%a.err" \
    --wrap="bash $HERE/code/task.sh $HERE $DEST $LIMIT"
echo "submitted array $ARRAY of $N jobs; output in $DEST"
