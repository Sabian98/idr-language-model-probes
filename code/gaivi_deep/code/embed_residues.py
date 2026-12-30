"""
Per-residue (not mean-pooled) embeddings of the 20,718 human regions, last layer, for one model and one sequence variant.

The mean-pooled embeddings of the linear probes hide where in the sequence a feature sits. An attention-pooled probe needs the residues themselves, so this
script keeps them: one flat float16 array of shape (total residues, hidden size) and an offsets array (regions + 1), so that region i is
flat[offsets[i]:offsets[i+1]]. Total residues are 2,172,899, so the file is 1.4 GB for ESM-2 8M (320) and 2.8 GB for ESM-2 150M (640).

  --family esm   residues are tokens 1..L between <cls> and <eos>
  --family t5    ProtT5 encoder, residues are tokens 0..L-1 before </s>, spaces between residues, rare letters to X
  --random-init S  keep the architecture and tokenizer of --model-dir but draw the weights at random with torch seed S (control without pretraining)
Variants are those of the linear-probe pipeline (same permutations, so the rows line up with its files):
  real  the sequence      scr  full scramble, default_rng(41)      win<w>  shuffles inside windows of w residues, default_rng(50 + w)
Output: <out>/res_<tag>_<variant>.npy and res_<tag>_<variant>_offsets.npy. Finished outputs are skipped, so a resubmitted job resumes.

    python embed_residues.py --model-dir ../models/esm2_t6_8M_UR50D --family esm --tag esm2_8M --variant real --seqs ../data/sequences.csv --out OUT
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
    ap.add_argument('--fp32', action='store_true', help='run the model in float32 (small models, random weights, local test)')
    ap.add_argument('--random-init', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    flat_path = os.path.join(a.out, f'res_{a.tag}_{a.variant}.npy')
    off_path = os.path.join(a.out, f'res_{a.tag}_{a.variant}_offsets.npy')
    if os.path.exists(flat_path) and os.path.exists(off_path):
        print('already done:', flat_path)
        return
    rows = list(csv.DictReader(open(a.seqs)))
    if a.limit:
        rows = rows[:a.limit]
    seqs = variant_sequences([r['sequence'] for r in rows], a.variant)
    lens = np.array([len(s) for s in seqs])
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = torch.float32 if (a.fp32 or dev == 'cpu') else torch.float16
    print(f'{a.tag} {a.variant}: {len(seqs)} sequences, {off[-1]} residues on {dev} in {dtype}', flush=True)
    if a.family == 'esm':
        from transformers import AutoConfig, AutoTokenizer, EsmModel
        tok = AutoTokenizer.from_pretrained(a.model_dir)
        if a.random_init is None:
            model = EsmModel.from_pretrained(a.model_dir, torch_dtype=dtype)
        else:
            torch.manual_seed(a.random_init)
            model = EsmModel(AutoConfig.from_pretrained(a.model_dir)).to(dtype)
        first = 1
    else:
        from transformers import AutoConfig, T5EncoderModel, T5Tokenizer
        tok = T5Tokenizer.from_pretrained(a.model_dir, do_lower_case=False, legacy=True)
        if a.random_init is None:
            model = T5EncoderModel.from_pretrained(a.model_dir, torch_dtype=dtype)
        else:
            torch.manual_seed(a.random_init)
            model = T5EncoderModel(AutoConfig.from_pretrained(a.model_dir)).to(dtype)
        first = 0
    model.to(dev).eval()
    D = model.config.hidden_size if hasattr(model.config, 'hidden_size') else model.config.d_model
    tmp = flat_path[:-4] + '.tmp.npy'
    mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(int(off[-1]), D))
    order = np.argsort(lens)
    t0 = time.time()
    for k in range(0, len(order), a.bs):
        ix = order[k:k + a.bs]
        batch = [seqs[i] for i in ix]
        if a.family == 't5':
            batch = [' '.join(list(s.translate(str.maketrans('UZOB', 'XXXX')))) for s in batch]
        enc = tok(batch, return_tensors='pt', padding=True, add_special_tokens=True)
        enc = {key: v.to(dev) for key, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state.float().cpu().numpy()
        assert np.isfinite(h).all(), 'non-finite embeddings'
        for j, i in enumerate(ix):
            mm[off[i]:off[i + 1]] = h[j, first:first + lens[i]].astype(np.float16)
        if (k // a.bs) % 50 == 0:
            print(f'  {k}/{len(order)}  {time.time() - t0:.0f}s', flush=True)
    mm.flush()
    del mm
    os.replace(tmp, flat_path)
    np.save(off_path, off)
    print('wrote', flat_path, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
