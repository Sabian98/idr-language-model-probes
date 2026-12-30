#!/bin/bash -l
# One-time setup on GAIVI (login node is fine). Reuses the conda env 'starling' (torch from PyPI, CUDA 12 bundled, NumPy below 2.4) if it exists and
# adds transformers, sentencepiece, safetensors and protobuf to it; otherwise creates a small env 'plm' the same way. No -u: conda's activate scripts use
# unset variables.
set -eo pipefail
source /apps/gaivi-environment.sh 2>/dev/null || true
source /apps/anaconda3/etc/profile.d/conda.sh
export PIP_CONSTRAINT="$HOME/.starling_pip_constraints.txt"
printf 'numpy<2.4\n' > "$PIP_CONSTRAINT"
if conda env list | grep -q '^starling '; then ENV=starling; else ENV=plm; fi
if [ "$ENV" = plm ] && ! conda env list | grep -q '^plm '; then
    conda create -y -n plm python=3.11
    conda activate plm
    pip install --upgrade pip setuptools wheel
    pip install "numpy<2.4" torch
else
    conda activate "$ENV"
fi
pip install transformers sentencepiece safetensors protobuf huggingface_hub
echo "$ENV" > "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.env_name"
python -c "import torch, transformers; print('env $ENV | torch', torch.__version__, '(weights-only loading needs 2.6 or newer) | transformers', transformers.__version__, '| CUDA build', torch.version.cuda)"
