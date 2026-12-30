#!/bin/bash
# Is each model already on GAIVI? Looks in the Hugging Face cache and, shallowly, in $HOME and /data/$USER. Changes nothing.
HF="${HF_HOME:-$HOME/.cache/huggingface}/hub"
echo "Hugging Face cache: $HF"
for m in models--facebook--esm2_t33_650M_UR50D models--Rostlab--prot_t5_xl_half_uniref50-enc models--Rostlab--prot_t5_xl_uniref50; do
    if [ -d "$HF/$m" ]; then echo "  cached: $m  ($(du -sh "$HF/$m" 2>/dev/null | cut -f1))"; else echo "  missing: $m"; fi
done
echo "Other copies (depth 4 under \$HOME and /data/\$USER):"
find "$HOME" "/data/$USER" -maxdepth 4 \( -iname '*esm2_t33*' -o -iname '*prot_t5*' -o -iname 'ProtT5*' \) 2>/dev/null | head -20
echo "Environment checks:"
source /apps/gaivi-environment.sh 2>/dev/null; source /apps/anaconda3/etc/profile.d/conda.sh 2>/dev/null
conda env list 2>/dev/null | grep -E '^(starling|plm) ' || echo "  no starling or plm conda env found"
