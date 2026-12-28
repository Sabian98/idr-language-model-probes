"""
Data for Figure 5 of the ISMB paper, one typical held-out nuclear localization signal region.

The probe is the one of pilot_mech_attribution.py (logistic regression on composition and the mean-pooled last-layer embedding of ESM-2, trained on the folds that do not contain the
region, folds grouped by mmseqs cluster). For every held-out region with an annotated nuclear localization signal the embedding part of the logit splits exactly into per-residue
contributions c_i = w . h_i / L, and the attribution AUC of a region is the AUC of c_i for residues inside the annotated motif against residues outside it. The example is chosen by a
rule and not by eye: among held-out regions of 40 to 120 residues (readable in a figure) it is the region whose attribution AUC is closest to the median. For that region the residues of the
longest annotated interval are shuffled in place once (fixed seed), which keeps composition and length, and the contributions and the probe logit are recomputed.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_attribution_example.py [--size 8M]
Writes <results_root>/pilot_composition/plm/attribution_example_<size>.npz and prints the region.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = load_mod('pilot_mech_attribution')
P, L_, PL, AA = M.P, M.L_, M.PL, M.AA
LABEL = 'nuclear localization signal'


def main(size='8M', lo=40, hi=120, seed=1):
    A, Y, T = P.load()
    reg = pd.read_csv(os.path.join(P.K, 'regions', 'regions.tsv'), sep='\t', usecols=['name', 'start', 'end']).set_index('name').loc[A.name]
    feats = L_.parse_features()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    seqs = A.sequence.tolist()
    comp = np.hstack([P.composition(seqs), P.log_len(A)])
    emb = np.load(os.path.join(P.OUT, 'plm', f'{PL.PREFIX[size]}_real.npz'))['last'].astype(np.float32)
    X = np.hstack([comp, emb])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    fold_of = np.zeros(len(A), int)
    for f, (_, te) in enumerate(folds):
        fold_of[te] = f
    iv = {}
    for i, (acc, s0, e0) in enumerate(zip(A.accession, reg.start, reg.end)):
        for ty, f0, f1, note in feats.get(acc, ()):
            if ty == 'MOTIF' and L_.norm_motif(note) == LABEL and L_.overlap(s0, e0, f0, f1) >= 0.8 * (f1 - f0 + 1):
                iv.setdefault(i, []).append((max(f0, s0) - s0, min(f1, e0) - s0))
    y = np.zeros(len(A), bool)
    y[list(iv)] = True
    emb_model = M.Embedder(PL.MODELS[size])
    cand, clfs, allrec = [], {}, []
    for f, (tr, te) in enumerate(folds):
        tf = [i for i in sorted(iv) if fold_of[i] == f]
        if not tf:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr])
        clfs[f] = clf
        w = clf[1].coef_[0] / clf[0].scale_
        w_aa, w_emb = w[:20], w[21:]
        for i, h in zip(tf, emb_model.residues([seqs[i] for i in tf])):
            L = len(seqs[i])
            inside = np.zeros(L, bool)
            for a, b in iv[i]:
                inside[a:b + 1] = True
            if inside.all() or not inside.any():
                continue
            a_emb = roc_auc_score(inside, h @ w_emb / L)
            a_comp = roc_auc_score(inside, w_aa[np.array([AA.index(c) for c in seqs[i]])] / L)   # the probe's weight on the amino acid fractions, per residue
            allrec.append((i, L, a_emb, a_comp))
            if lo <= L <= hi:
                cand.append((i, f, a_emb))
    aucs = np.array([c[2] for c in cand])
    print(f'{len(cand)} held-out NLS regions of {lo} to {hi} residues, attribution AUC median {np.median(aucs):.3f}, IQR {np.percentile(aucs, 25):.3f} to {np.percentile(aucs, 75):.3f}')
    i, f, auc = cand[int(np.argmin(np.abs(aucs - np.median(aucs))))]
    clf = clfs[f]
    w_emb = (clf[1].coef_[0] / clf[0].scale_)[21:]
    seq, L = seqs[i], len(seqs[i])
    a, b = max(iv[i], key=lambda t: t[1] - t[0])
    rng = np.random.default_rng(seed)
    w = list(seq[a:b + 1])
    rng.shuffle(w)
    shuf = seq[:a] + ''.join(w) + seq[b + 1:]
    h0, h1 = emb_model.residues([seq, shuf])
    inside = np.zeros(L, bool)
    for s0, s1 in iv[i]:
        inside[s0:s1 + 1] = True

    def logit(s, h):
        return float(clf.decision_function(np.hstack([M.comp_features(s), h.mean(0)])[None, :])[0])

    allrec = np.array(allrec)
    print(f'all held-out NLS regions {len(allrec)}: attribution AUC embedding mean {allrec[:, 2].mean():.3f}, composition mean {allrec[:, 3].mean():.3f}')
    np.savez(os.path.join(P.OUT, 'plm', f'attribution_example_{size}.npz'), all_len=allrec[:, 1], all_auc_emb=allrec[:, 2], all_auc_comp=allrec[:, 3], seq=seq, shuf=shuf, inside=inside, a=a, b=b, c_orig=h0 @ w_emb / L, c_shuf=h1 @ w_emb / L,
             logit_orig=logit(seq, h0), logit_shuf=logit(shuf, h1), auc=auc, accession=A.accession.iloc[i], name=A.name.iloc[i])
    print('chosen region', A.name.iloc[i], A.accession.iloc[i], 'length', L, 'motif', seq[a:b + 1], '->', shuf[a:b + 1], f'attribution AUC {auc:.3f}',
          f'logit {logit(seq, h0):.2f} -> {logit(shuf, h1):.2f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='8M')
    main(ap.parse_args().size)
