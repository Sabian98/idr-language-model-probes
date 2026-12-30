"""
Download only the model files that are missing from the Hugging Face cache (run once on the login node, which has internet), and check them against the
hashes that the Hub lists. Nothing is downloaded if the model is already cached.

  ESM-2 650M   facebook/esm2_t33_650M_UR50D                 model.safetensors (about 2,610 MB) plus config and tokenizer files
  ProtT5-XL    Rostlab/prot_t5_xl_half_uniref50-enc         pytorch_model.bin (about 2,416 MB, pickle format) plus spiece.model and config files
The ProtT5 checkpoint exists only as a pickle .bin. transformers loads it with torch.load in weights-only mode when torch is 2.6 or newer, which refuses
arbitrary code; check torch first (setup_env.sh prints it). The model cards list no license for ProtT5 (see the ProtTrans repository).

    python prefetch.py [--models esm2_650M prott5_xl] [--dry-run]
Cache location: $HF_HOME/hub or ~/.cache/huggingface/hub. Prints the snapshot directory of each model for the jobs.
"""
import argparse
import hashlib
import os

from huggingface_hub import HfApi, snapshot_download

MODELS = {
    'esm2_650M': ('facebook/esm2_t33_650M_UR50D', ['config.json', 'model.safetensors', 'vocab.txt', 'special_tokens_map.json', 'tokenizer_config.json']),
    'prott5_xl': ('Rostlab/prot_t5_xl_half_uniref50-enc', ['config.json', 'pytorch_model.bin', 'spiece.model', 'special_tokens_map.json', 'tokenizer_config.json']),
}


def cached(repo, files):
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(repo, f), str) for f in files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    api = HfApi()
    for tag in a.models:
        repo, files = MODELS[tag]
        if cached(repo, files):
            print(f'{tag}: already cached ({repo})')
        elif a.dry_run:
            info = api.model_info(repo, files_metadata=True)
            size = sum((s.size or 0) for s in info.siblings if s.rfilename in files)
            print(f'{tag}: NOT cached, would download {size / 1e6:.0f} MB from {repo}')
            continue
        else:
            print(f'{tag}: downloading {repo} ...', flush=True)
            snapshot_download(repo, allow_patterns=files)
        d = snapshot_download(repo, allow_patterns=files, local_files_only=True)
        info = api.model_info(repo, files_metadata=True)
        for s in info.siblings:
            if s.rfilename in files and s.lfs:
                p = os.path.join(d, s.rfilename)
                h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
                print(f'   {s.rfilename}: {os.path.getsize(p) / 1e6:.0f} MB, sha256 {"matches the Hub" if h == s.lfs.sha256 else "MISMATCH"}')
        print(f'   snapshot directory: {d}')


if __name__ == '__main__':
    main()
