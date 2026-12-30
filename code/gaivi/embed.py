"""
Mean-pooled protein language model embeddings of the 20,718 human regions of the composition pilot, for one model and one sequence variant.

  --family esm   ESM-2 (EsmModel, residues are tokens 1..L between <cls> and <eos>)
  --family t5    ProtT5 encoder (T5EncoderModel, residues are tokens 0..L-1 before </s>, spaces between residues, rare letters to X)
Variants, identical to the Mac pipeline (scripts/pilot_plm.py), so the rows line up with the 8M, 35M and 150M files:
  real       the sequence
  scr        a full scramble, rng = default_rng(41), permutation of the residues of each sequence in file order
  win<w>     residues shuffled inside consecutive windows of w residues, rng = default_rng(50 + w)
Output: <out>/<model>_<variant>.npz with last (final layer) and mid (middle layer) mean-pooled over residues, float16, and names.
Existing outputs are skipped, so a resubmitted job resumes.

    python embed.py --model-dir <dir or hub id> --family esm --tag esm2_650M --variant real --seqs ../data/sequences.csv --out OUT [--limit N]
"""
import argparse
import csv
import os
import time

import numpy as np
import torch


def window_shuffle(seqs, w, seed):
    rng = np.random.default_rng(seed)
    out = []
    for s in seqs:
        a = list(s)
        for i in range(0, len(a), w):
            chunk = a[i:i + w]
            rng.shuffle(chunk)
            a[i:i + w] = chunk
        out.append(''.join(a))
    return out


def variant_sequences(seqs, variant):
    if variant == 'real':
        return seqs
    if variant == 'scr':
        rng = np.random.default_rng(41)
        return [''.join(rng.permutation(list(s))) for s in seqs]
    if variant.startswith('win'):
        w = int(variant[3:])
        return window_shuffle(seqs, w, 50 + w)
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--family', required=True, choices=['esm', 't5'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seqs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--fp32', action='store_true', help='keep the model in float32 (the local test)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'{a.tag}_{a.variant}.npz')
    if os.path.exists(path):
        print('already done:', path)
        return
    rows = list(csv.DictReader(open(a.seqs)))
    if a.limit:
        rows = rows[:a.limit]
    names = [r['name'] for r in rows]
    seqs = variant_sequences([r['sequence'] for r in rows], a.variant)
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = torch.float32 if (a.fp32 or dev == 'cpu') else torch.float16
    print(f'{a.tag} {a.variant}: {len(seqs)} sequences on {dev} in {dtype}', flush=True)
    if a.family == 'esm':
        from transformers import AutoTokenizer, EsmModel
        tok = AutoTokenizer.from_pretrained(a.model_dir)
        model = EsmModel.from_pretrained(a.model_dir, torch_dtype=dtype)
        n_layers = model.config.num_hidden_layers
    else:
        from transformers import T5EncoderModel, T5Tokenizer
        tok = T5Tokenizer.from_pretrained(a.model_dir, do_lower_case=False, legacy=True)
        model = T5EncoderModel.from_pretrained(a.model_dir, torch_dtype=dtype)
        n_layers = model.config.num_layers
    model.to(dev).eval()
    mid_i = n_layers // 2
    d = model.config.hidden_size if hasattr(model.config, 'hidden_size') else model.config.d_model
    last, mid = np.zeros((len(seqs), d), np.float32), np.zeros((len(seqs), d), np.float32)
    order = np.argsort([len(s) for s in seqs])
    t0 = time.time()
    for k in range(0, len(order), a.bs):
        ix = order[k:k + a.bs]
        batch = [seqs[i] for i in ix]
        if a.family == 't5':
            batch = [' '.join(list(s.translate(str.maketrans('UZOB', 'XXXX')))) for s in batch]
        enc = tok(batch, return_tensors='pt', padding=True, add_special_tokens=True)
        enc = {key: v.to(dev) for key, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        lens = torch.tensor([len(seqs[i]) for i in ix], device=dev)
        m = torch.zeros(enc['attention_mask'].shape, dtype=torch.float32, device=dev)
        for j, l in enumerate(lens.tolist()):
            if a.family == 'esm':
                m[j, 1:l + 1] = 1.0
            else:
                m[j, :l] = 1.0
        m = m[:, :, None]
        for dst, h in ((last, out.last_hidden_state), (mid, out.hidden_states[mid_i])):
            dst[ix] = ((h.float() * m).sum(1) / m.sum(1)).cpu().numpy()
        if (k // a.bs) % 50 == 0:
            print(f'  {k}/{len(order)}  {time.time() - t0:.0f}s', flush=True)
    assert np.isfinite(last).all() and np.isfinite(mid).all(), 'non-finite embeddings'
    np.savez_compressed(path, last=last.astype(np.float16), mid=mid.astype(np.float16), names=np.array(names))
    print('wrote', path, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
