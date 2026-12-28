"""
a well-known protein language model as the order-aware feature source, with composition kept out of the way.

ESM-2 (8 million parameters, facebook/esm2_t6_8M_UR50D, already in the local Hugging Face cache) embeds every region, mean-pooled over residues, from
its last layer and from layer 3. A linear probe (logistic regression, the same one as in the order-feature round) predicts each label from
  comp            the 20 residue fractions and log length
  comp + plm      composition plus the embedding of the real sequence
  comp + plm_scr  composition plus the embedding of one scramble of the sequence, which keeps composition and destroys order (negative control,
                  as in the composition-preserving shuffles of the language-model literature)
Folds are grouped by mmseqs cluster and intervals come from a cluster bootstrap. The same probes are run on the 40 planted labels of the positive
control (rule AUC 0.60) to show whether the model sees order at all.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/pilot_plm.py --stage embed|probe|scales|strict|extra|all
Writes <results_root>/pilot_composition/plm/.
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load_mod('pilot_composition_patterning')
C = load_mod('pilot_cnn')
OUT = os.path.join(P.OUT, 'plm')
MODEL = 'facebook/esm2_t6_8M_UR50D'
NAS_ESM = os.environ.get('ESM2_DIR', os.path.join(P['project_root'], 'external', 'esm2'))   # folders esm2_t12_35M_UR50D, esm2_t30_150M_UR50D
PREFIX = {'8M-rand': 'esm2_8M_randinit', '150M-rand': 'esm2_150M_randinit', '8M': 'esm2_8M', '35M': 'esm2_35M', '150M': 'esm2_150M', '650M': 'esm2_650M', 'prott5': 'prott5_xl'}   # embedding file prefixes; 650M and prott5 come from GAIVI_PLM
MODELS = {'8M': MODEL, '35M': os.path.join(NAS_ESM, 'esm2_t12_35M_UR50D'), '150M': os.path.join(NAS_ESM, 'esm2_t30_150M_UR50D')}


def embed(seqs, scramble_seed=None, bs=64, model_path=MODEL, random_seed=None):
    """Mean-pooled embeddings. With random_seed the architecture and tokenizer of model_path are used but the weights are freshly initialized (control without pretraining)."""
    from transformers import AutoConfig, AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if random_seed is None:
        model = EsmModel.from_pretrained(model_path, local_files_only=True).eval()
    else:
        torch.manual_seed(random_seed)
        model = EsmModel(AutoConfig.from_pretrained(model_path, local_files_only=True)).eval()
    mid_i = model.config.num_hidden_layers // 2
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(dev)
    if scramble_seed is not None:
        rng = np.random.default_rng(scramble_seed)
        seqs = [''.join(rng.permutation(list(s))) for s in seqs]
    order = np.argsort([len(s) for s in seqs])
    last, mid = np.zeros((len(seqs), model.config.hidden_size), np.float32), np.zeros((len(seqs), model.config.hidden_size), np.float32)
    t0 = time.time()
    for a in range(0, len(order), bs):
        ix = order[a:a + bs]
        enc = tok([seqs[i] for i in ix], return_tensors='pt', padding=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        L = enc['attention_mask'].sum(1) - 2
        m = torch.zeros_like(enc['attention_mask'], dtype=torch.float32)
        for j, l in enumerate(L.tolist()):
            m[j, 1:l + 1] = 1.0
        m = m[:, :, None]
        for dst, h in ((last, out.last_hidden_state), (mid, out.hidden_states[mid_i])):
            dst[ix] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
        if (a // bs) % 50 == 0:
            print(f'  embedded {a}/{len(order)} {time.time() - t0:.0f}s', flush=True)
    return last, mid


def stage_embed(size='8M'):
    if size not in MODELS:
        raise SystemExit(f'{size}: embeddings come from the GAIVI_PLM stage (gaivi/GAIVI_PLM); copy the npz files into {OUT} and run --stage probe --model {size}')
    os.makedirs(OUT, exist_ok=True)
    A, Y, T = P.load()
    seqs = A.sequence.tolist()
    for tag, seed in (('real', None), ('scr', 41)):
        path = os.path.join(OUT, f'esm2_{size}_{tag}.npz')
        if os.path.exists(path):
            continue
        print('embedding', size, tag, flush=True)
        last, mid = embed(seqs, seed, model_path=MODELS[size])
        np.savez_compressed(path, last=last, mid=mid)


def stage_probe(draws=100, size='8M'):
    suf = '' if size == '8M' else f'_{size}'
    A, Y, T = P.load()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    emb = {t: dict(np.load(os.path.join(OUT, f'{PREFIX[size]}_{t}.npz'))) for t in ('real', 'scr')}
    for t in emb:
        if 'names' in emb[t]:
            assert list(emb[t]['names']) == A.name.tolist(), f'{size} {t}: region order differs from the pilot table'
        emb[t] = {k: v.astype(np.float32) for k, v in emb[t].items() if k in ('last', 'mid')}
    sets = {'comp': comp}
    for layer in ('last', 'mid'):
        sets[f'plm_{layer}'] = np.hstack([comp, emb['real'][layer]])
        sets[f'plm_{layer}_scr'] = np.hstack([comp, emb['scr'][layer]])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    ones = np.ones((1, len(A)))
    # ---------------------------------------------------------------------------- real terms
    pt, bs = {}, {}
    for nm, X in sets.items():
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        pt[nm] = P.weighted_auc(S, Y, ones)[0]
        bs[nm] = P.weighted_auc(S, Y, W)
        T[f'auc_{nm}'] = pt[nm]
        print('real terms', nm, 'median AUC %.4f' % np.median(pt[nm]), flush=True)
    summ = {'median_auc': {k: float(np.median(v)) for k, v in pt.items()}}
    for layer in ('last', 'mid'):
        k = f'plm_{layer}'
        for lab, a, b in (('gain', k, 'comp'), ('net_gain', k, k + '_scr')):
            d = bs[a] - bs[b]
            dd = pt[a] - pt[b]
            T[f'{k}_{lab}'] = dd
            summ[f'{k}_{lab}'] = {'mean': float(dd.mean()), 'median': float(np.median(dd)),
                                  'mean_ci': [float(np.percentile(d.mean(1), 2.5)), float(np.percentile(d.mean(1), 97.5))],
                                  'terms_ci_above_zero': int((np.percentile(d, 2.5, axis=0) > 0).sum()), 'terms': int(d.shape[1]),
                                  'terms_gain_above_0.02': int((dd > 0.02).sum())}
        g, n_ = summ[f'{k}_gain'], summ[f'{k}_net_gain']
        print('  %-9s gain over composition %+.4f [%+.4f, %+.4f]  over scrambled control %+.4f [%+.4f, %+.4f]  terms net CI>0: %d of %d  (gain>0.02: %d)' % (
            k, g['mean'], *g['mean_ci'], n_['mean'], *n_['mean_ci'], n_['terms_ci_above_zero'], n_['terms'], g['terms_gain_above_0.02']), flush=True)
    T.to_csv(os.path.join(OUT, f'auc_plm{suf}.csv'), index=False)
    json.dump(summ, open(os.path.join(OUT, f'summary_plm{suf}.json'), 'w'), indent=1)
    # ---------------------------------------------------------------------------- planted labels
    Yp, M = C.build_planted(A)
    for nm, X in sets.items():
        S = P.oof_scores(X, Yp, folds, 'logit', C=0.1)
        M[f'auc_{nm}'] = P.weighted_auc(S, Yp, ones)[0]
        print('planted', nm, 'done', flush=True)
    M.to_csv(os.path.join(OUT, f'auc_plm_planted{suf}.csv'), index=False)
    rows = []
    for ty, x in M.groupby('type'):
        r = {'type': ty, 'rule_auc': x.auc_true_score.mean(), 'comp': x.auc_comp.mean()}
        for layer in ('last', 'mid'):
            r[f'{layer}_gain'] = (x[f'auc_plm_{layer}'] - x.auc_comp).mean()
            r[f'{layer}_gain_scr'] = (x[f'auc_plm_{layer}_scr'] - x.auc_comp).mean()
        rows.append(r)
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('\nplanted labels at rule AUC 0.60 (mean over 8 replicates; ideal gain about 0.10). Hand-built features gave moment +0.094, charge +0.076, SR tracts +0.039')
    print(R.round(4).to_string(index=False))
    R.to_csv(os.path.join(OUT, f'summary_plm_planted{suf}.csv'), index=False)


# ------------------------------------------------------------------------------------------------ scale scan and stricter folds
WINDOWS = (3, 5, 10, 20, 40, 80)


def window_shuffle(seqs, w, seed):
    """Shuffle the residues inside consecutive windows of w residues: composition at scales of w and above is kept, order inside windows is lost."""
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


def _bootstrap_weights(groups, draws, seed=7):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    return np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)


def _gain_row(label, pt, bs, base='comp'):
    d = bs[label] - bs[base]
    dd = pt[label] - pt[base]
    return {'set': label, 'median_auc': float(np.median(pt[label])), 'gain': float(dd.mean()),
            'ci_lo': float(np.percentile(d.mean(1), 2.5)), 'ci_hi': float(np.percentile(d.mean(1), 97.5)),
            'terms_gain_above_0.02': int((dd > 0.02).sum())}


def stage_scales(draws=100):
    os.makedirs(OUT, exist_ok=True)
    A, Y, T = P.load()
    seqs = A.sequence.tolist()
    for w in WINDOWS:
        path = os.path.join(OUT, f'esm2_8M_win{w}.npz')
        if os.path.exists(path):
            continue
        print('embedding windows of', w, flush=True)
        last, mid = embed(window_shuffle(seqs, w, 50 + w), None)
        np.savez_compressed(path, last=last, mid=mid)
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(seqs), P.log_len(A)])
    sets = {'comp': comp}
    sets['real'] = np.hstack([comp, np.load(os.path.join(OUT, 'esm2_8M_real.npz'))['last']])
    for w in WINDOWS:
        sets[f'win{w}'] = np.hstack([comp, np.load(os.path.join(OUT, f'esm2_8M_win{w}.npz'))['last']])
    sets['full_scramble'] = np.hstack([comp, np.load(os.path.join(OUT, 'esm2_8M_scr.npz'))['last']])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    W = _bootstrap_weights(groups, draws)
    ones = np.ones((1, len(A)))
    pt, bs = {}, {}
    for nm, X in sets.items():
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        pt[nm], bs[nm] = P.weighted_auc(S, Y, ones)[0], P.weighted_auc(S, Y, W)
        print('scales', nm, 'median AUC %.4f' % np.median(pt[nm]), flush=True)
    R = pd.DataFrame([_gain_row(k, pt, bs) for k in sets if k != 'comp'])
    R.to_csv(os.path.join(OUT, 'summary_scales.csv'), index=False)
    pd.set_option('display.width', 200)
    print('\nwindow shuffle: ESM-2 8M last layer probe, gain over composition (mean over 379 terms, cluster bootstrap)')
    print(R.round(4).to_string(index=False), flush=True)


def stage_strict(draws=100):
    import subprocess
    import tempfile
    A, Y, T = P.load()
    seqs = A.sequence.tolist()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    pgroups = A.accession.map(cl).to_numpy()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, 'regions.fasta')
        with open(fa, 'w') as f:
            for i, s in enumerate(seqs):
                f.write(f'>{i}\n{s}\n')
        subprocess.run([os.path.expanduser('~/miniforge3/envs/mmseqs/bin/mmseqs'), 'easy-cluster', fa, os.path.join(td, 'clu'), os.path.join(td, 'tmp'),
                        '--min-seq-id', '0.25', '-c', '0.4', '--cov-mode', '0', '-s', '7.5', '--threads', '6', '-v', '1'], check=True)
        rc = pd.read_csv(os.path.join(td, 'clu_cluster.tsv'), sep='\t', header=None, names=['rep', 'member'])
    rgroups = np.zeros(len(seqs), dtype=int)
    rep_of = dict(zip(rc.member.astype(int), rc.rep.astype(int)))
    for i in range(len(seqs)):
        rgroups[i] = rep_of.get(i, i)
    parent = np.arange(len(seqs))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in (pgroups, rgroups):
        first = {}
        for i, k in enumerate(g):
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    comp_id = np.array([find(i) for i in range(len(seqs))])
    sizes = pd.Series(comp_id).value_counts()
    print('region clusters', len(np.unique(rgroups)), '| connected groups', len(sizes), '| largest group %.1f%% of regions' % (100 * sizes.iloc[0] / len(seqs)), flush=True)
    comp = np.hstack([P.composition(seqs), P.log_len(A)])
    sets = {'comp': comp, 'real': np.hstack([comp, np.load(os.path.join(OUT, 'esm2_8M_real.npz'))['last']]),
            'full_scramble': np.hstack([comp, np.load(os.path.join(OUT, 'esm2_8M_scr.npz'))['last']])}
    folds = list(GroupKFold(5).split(comp, groups=comp_id))
    W = _bootstrap_weights(comp_id, draws)
    ones = np.ones((1, len(A)))
    pt, bs = {}, {}
    for nm, X in sets.items():
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        pt[nm], bs[nm] = P.weighted_auc(S, Y, ones)[0], P.weighted_auc(S, Y, W)
        print('strict', nm, 'median AUC %.4f' % np.median(pt[nm]), flush=True)
    R = pd.DataFrame([_gain_row(k, pt, bs) for k in ('real', 'full_scramble')])
    R.to_csv(os.path.join(OUT, 'summary_strict.csv'), index=False)
    print('\nstricter folds (protein clusters joined with region clusters at 25 percent identity): gain over composition')
    print(R.round(4).to_string(index=False), flush=True)


def stage_winprobe(size, draws=100):
    """Gain over composition of the embedding of the real sequence, of windows shuffled inside 10 and 40 residues and of a full scramble (GAIVI variants)."""
    A, Y, T = P.load()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    sets = {'comp': comp}
    for v in ('real', 'win40', 'win10', 'scr'):
        z = np.load(os.path.join(OUT, f'{PREFIX[size]}_{v}.npz'))
        assert list(z['names']) == A.name.tolist(), f'{size} {v}: region order differs'
        sets[v] = np.hstack([comp, z['last'].astype(np.float32)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    W = _bootstrap_weights(groups, draws)
    ones = np.ones((1, len(A)))
    pt, bs = {}, {}
    for nm, X in sets.items():
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        pt[nm], bs[nm] = P.weighted_auc(S, Y, ones)[0], P.weighted_auc(S, Y, W)
        print('winprobe', size, nm, 'median AUC %.4f' % np.median(pt[nm]), flush=True)
    R = pd.DataFrame([_gain_row(k, pt, bs) for k in sets if k != 'comp'])
    R.to_csv(os.path.join(OUT, f'summary_win_{size}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(f'\nwindow shuffles, {size}: gain over composition (mean over 379 terms, cluster bootstrap)')
    print(R.round(4).to_string(index=False), flush=True)


def stage_randinit(size, seed=0):
    """Embed the real and scrambled sequences with a randomly initialized copy of the architecture (no pretraining), then probe like any model."""
    os.makedirs(OUT, exist_ok=True)
    A, Y, T = P.load()
    seqs = A.sequence.tolist()
    for tag, sseed in (('real', None), ('scr', 41)):
        path = os.path.join(OUT, f'{PREFIX[size + "-rand"]}_{tag}.npz')
        if os.path.exists(path):
            continue
        print('embedding randomly initialized', size, tag, flush=True)
        last, mid = embed(seqs, sseed, model_path=MODELS[size], random_seed=seed)
        np.savez_compressed(path, last=last, mid=mid, names=np.array(A.name.tolist()))
    stage_probe(size=size + '-rand')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['embed', 'probe', 'scales', 'strict', 'all', 'extra', 'winprobe', 'randinit'])
    ap.add_argument('--model', default='8M', choices=list(PREFIX), help='model for embed and probe (scales and strict use 8M; 650M and prott5 have no local embed, only probe)')
    a = ap.parse_args()
    if a.stage in ('embed', 'all'):
        stage_embed(a.model)
    if a.stage in ('probe', 'all'):
        stage_probe(size=a.model)
    if a.stage == 'winprobe':
        stage_winprobe(a.model)
    if a.stage == 'randinit':
        stage_randinit(a.model)
    if a.stage in ('strict', 'extra'):
        stage_strict()
    if a.stage in ('scales', 'extra'):
        stage_scales()
