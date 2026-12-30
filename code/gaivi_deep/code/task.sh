#!/bin/bash
# One array task: line $SLURM_ARRAY_TASK_ID of jobs.tsv (TAG FAMILY VARIANT RANDOM_INIT MODEL_DIR PRECISION). Called by submit.sh.
# Embeds the residues of one model and variant (skipped when finished), then trains the shallow and the deep probe on them.
# The line "none" has no embedding: it trains the same two heads on composition alone (the control for extra capacity).
set -eo pipefail
HERE="$1"; OUT="$2"; LIMIT="${3:-0}"
source /apps/gaivi-environment.sh 2>/dev/null || true
source /apps/anaconda3/etc/profile.d/conda.sh
conda activate "$(cat "$HERE/.env_name")"
nvidia-smi -L || true
IFS=$'\t' read -r TAG FAMILY VARIANT RINIT MODEL PREC <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$HERE/jobs.tsv")"
echo "task $SLURM_ARRAY_TASK_ID: $TAG $FAMILY $VARIANT random-init=$RINIT $MODEL $PREC (limit $LIMIT)"
TEST=(); [ "$LIMIT" != 0 ] && TEST=(--limit "$LIMIT")
PROBE_TEST=(); [ "$LIMIT" != 0 ] && PROBE_TEST=(--limit "$LIMIT" --max-terms 40 --max-epochs 5 --seeds 1)
if [ "$TAG" != none ]; then
    FP=(); [ "$PREC" = fp32 ] && FP=(--fp32)
    RI=(); [ "$RINIT" != "-" ] && RI=(--random-init "$RINIT")
    python "$HERE/code/embed_residues.py" --model-dir "$HERE/models/$MODEL" --family "$FAMILY" --tag "$TAG" --variant "$VARIANT" \
        --seqs "$HERE/data/sequences.csv" --out "$OUT" --bs 16 "${FP[@]}" "${RI[@]}" "${TEST[@]}"
    for PROBE in shallow deep; do
        python "$HERE/code/probe_deep.py" --data "$HERE/data/probe_data.npz" --emb-dir "$OUT" --tag "$TAG" --variant "$VARIANT" \
            --probe "$PROBE" --out "$OUT" "${PROBE_TEST[@]}"
    done
else
    for PROBE in shallow deep; do
        python "$HERE/code/probe_deep.py" --data "$HERE/data/probe_data.npz" --inputs comp --probe "$PROBE" --out "$OUT" "${PROBE_TEST[@]}"
    done
fi
