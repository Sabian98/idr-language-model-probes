#!/bin/bash
# One array task: line $SLURM_ARRAY_TASK_ID of jobs.tsv (FAMILY TAG VARIANT). Called by submit.sh.
set -eo pipefail
HERE="$1"; OUT="$2"; LIMIT="${3:-0}"
source /apps/gaivi-environment.sh 2>/dev/null || true
source /apps/anaconda3/etc/profile.d/conda.sh
conda activate "$(cat "$HERE/.env_name")"
export HF_HUB_OFFLINE=1
nvidia-smi -L || true
IFS=$'\t' read -r FAMILY TAG VARIANT <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$HERE/jobs.tsv")"
echo "task $SLURM_ARRAY_TASK_ID: $FAMILY $TAG $VARIANT (limit $LIMIT)"
case "$TAG" in
  esm2_650M) REPO=facebook/esm2_t33_650M_UR50D; BS=16 ;;
  prott5_xl) REPO=Rostlab/prot_t5_xl_half_uniref50-enc; BS=8 ;;
  *) echo "unknown model tag $TAG"; exit 1 ;;
esac
MODEL_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$REPO', local_files_only=True))")
echo "model directory: $MODEL_DIR"
python "$HERE/code/embed.py" --model-dir "$MODEL_DIR" --family "$FAMILY" --tag "$TAG" --variant "$VARIANT" \
    --seqs "$HERE/data/sequences.csv" --out "$OUT" --bs "$BS" --limit "$LIMIT"
