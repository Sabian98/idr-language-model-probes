"""
ISMB paper: does the language-model gain depend on very short regions? Earlier work on human IDRs analyzed regions of at least 40 residues, so the comparison is repeated
on the regions of at least 40 residues alone. Probes are trained and evaluated within this subset (folds grouped by protein cluster, same linear probes and cluster
bootstrap as the main analysis), on the Gene Ontology terms that keep at least 200 regions inside and outside the term. The gain over composition is reported next to the
gain of the full analysis on the same terms.
    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_length_cutoff.py --size prott5 [--min-len 40]
Needs the outputs of pilot_composition_patterning.py and pilot_plm.py. Writes <results_root>/pilot_composition/plm/summary_length<min_len>_<size>.csv and
terms_length<min_len>_<size>.csv.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load_mod('pilot_composition_patterning')
PL = load_mod('pilot_plm')
PLM = os.path.join(P.OUT, 'plm')
MIN_REGIONS = 200


def run(size, min_len, draws=100):
    A, Y, T = P.load()
    keep = A.sequence.str.len().to_numpy() >= min_len
    A, Y = A[keep].reset_index(drop=True), Y[keep]
    npos = Y.sum(0)
    ok = (npos >= MIN_REGIONS) & (len(A) - npos >= MIN_REGIONS)
    print('regions of at least %d residues: %d of %d, proteins %d | terms kept %d of %d' % (min_len, keep.sum(), len(keep), A.accession.nunique(), ok.sum(), len(ok)), flush=True)
    Y, T = Y[:, ok], T[ok].reset_index(drop=True)
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    emb = dict(np.load(os.path.join(PLM, f'{PL.PREFIX[size]}_real.npz')))['last'][keep]
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    S = {}
    for nm, X in {'comp': comp, 'plm': np.hstack([comp, emb])}.items():
        S[nm] = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        print('probe', nm, 'done', flush=True)
    one = np.ones((1, len(A)))
    pt = {nm: P.weighted_auc(S[nm], Y, one)[0] for nm in S}
    bs = {nm: P.weighted_auc(S[nm], Y, W) for nm in S}
    d = bs['plm'] - bs['comp']
    full = pd.read_csv(os.path.join(PLM, 'auc_plm.csv' if size == '8M' else f'auc_plm_{size}.csv')).set_index('id').loc[T.id]
    per_term = pd.DataFrame({'id': T.id, 'name': T.name, 'n_regions': Y.sum(0), 'auc_comp': pt['comp'], 'auc_plm': pt['plm'], 'gain': pt['plm'] - pt['comp'],
                             'gain_full_analysis': full.plm_last_gain.to_numpy()})
    per_term.to_csv(os.path.join(PLM, f'terms_length{min_len}_{size}.csv'), index=False)
    row = {'min_len': min_len, 'regions': len(A), 'proteins': A.accession.nunique(), 'terms': int(ok.sum()), 'mean_gain': float(per_term.gain.mean()),
           'ci_lo': float(np.percentile(d.mean(1), 2.5)), 'ci_hi': float(np.percentile(d.mean(1), 97.5)), 'median_auc_comp': float(np.median(pt['comp'])),
           'median_auc_plm': float(np.median(pt['plm'])), 'mean_gain_full_analysis_same_terms': float(per_term.gain_full_analysis.mean()),
           'terms_gain_above_0.02': int((per_term.gain > 0.02).sum())}
    R = pd.DataFrame([row])
    R.to_csv(os.path.join(PLM, f'summary_length{min_len}_{size}.csv'), index=False)
    pd.set_option('display.width', 220)
    print(R.round(4).T.to_string(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='prott5')
    ap.add_argument('--min-len', type=int, default=40)
    a = ap.parse_args()
    run(a.size, a.min_len)
