"""
ISMB paper: do known short linear motifs and repeats explain the language-model gain? Earlier work on the human IDR-ome (Pritisanac et al., PNAS 2026) counted
motif and repeat features among its bulk features. This script counts the matches of the motif patterns of that work in every region and fits the same probe as the
other hand-built feature sets (composition plus the log of one plus each count, logistic regression with C = 0.1, folds grouped by protein cluster, cluster bootstrap),
reporting AUC and AUPR.
    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_motif_features.py --motifs /path/to/MOTIFS.txt
MOTIFS.txt has one pattern per line (id=NAME<TAB>m=REGEX) and comes from https://github.com/IPritisanac/IDR_ES (src/utils/parameters/MOTIFS.txt). It is not shipped with
this repository. Patterns for single residues and residue classes are skipped because composition already covers them. Overlapping matches are counted, and the
anchors ^ and $ refer to the ends of the region.
Writes <results_root>/pilot_composition/plm/summary_motifs.csv, motif_per_term.csv and motif_counts.npz.
"""
import argparse
import importlib.util
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load_mod('pilot_composition_patterning')
AU = load_mod('ismb_aupr')
PLM = os.path.join(P.OUT, 'plm')
MIN_REGIONS = 100
SKIP = ('AA_', 'acidic', 'basic', 'aliphatic', 'polar_fraction', 'chain_expanding', 'aromatic', 'disorder_promoting', 'R_plus_Y')


def read_patterns(path):
    pats = {}
    for line in open(path):
        line = line.rstrip('\n')
        if not line.startswith('id='):
            continue
        ident, regex = line.split('\t')
        ident, regex = ident[3:], regex[2:]
        if ident.startswith(SKIP) or ident in SKIP:
            continue
        pats[ident] = re.compile('(?=(' + regex + '))')
    return pats


def count_matrix(seqs, pats):
    X = np.zeros((len(seqs), len(pats)), dtype=np.float32)
    for j, rx in enumerate(pats.values()):
        for i, s in enumerate(seqs):
            X[i, j] = sum(1 for _ in rx.finditer(s))
    return X


def run(motif_path, draws=100):
    A, Y, T = P.load()
    pats = read_patterns(motif_path)
    counts = count_matrix(A.sequence.tolist(), pats)
    present = (counts > 0).sum(0)
    keep = present >= MIN_REGIONS
    ids = np.array(list(pats))
    print('patterns read %d, kept %d with matches in at least %d regions' % (len(ids), keep.sum(), MIN_REGIONS), flush=True)
    print('dropped:', ', '.join(f'{i}({n})' for i, n in zip(ids[~keep], present[~keep])), flush=True)
    np.savez(os.path.join(PLM, 'motif_counts.npz'), counts=counts, ids=ids, keep=keep)
    M = np.log1p(counts[:, keep])
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    S = {'comp': P.oof_scores(comp, Y, folds, 'logit', C=0.1)}
    print('probe comp done', flush=True)
    S['motif'] = P.oof_scores(np.hstack([comp, M]), Y, folds, 'logit', C=0.1)
    print('probe motif done', flush=True)
    srng = np.random.default_rng(7)
    scr = [''.join(srng.permutation(list(s))) for s in A.sequence]
    S['motif_scr'] = P.oof_scores(np.hstack([comp, np.log1p(count_matrix(scr, pats)[:, keep])]), Y, folds, 'logit', C=0.1)
    print('probe motif on scrambled copy done', flush=True)
    one = np.ones((1, len(A)))
    auc = {k: P.weighted_auc(S[k], Y, one)[0] for k in S}
    bauc = {k: P.weighted_auc(S[k], Y, W) for k in S}
    d = bauc['motif'] - bauc['comp']
    ap = {k: np.array([average_precision_score(Y[:, j], S[k][:, j]) for j in range(Y.shape[1])]) for k in S}
    bap = {k: AU.weighted_ap(S[k], Y, W) for k in ('comp', 'motif')}
    da = bap['motif'] - bap['comp']
    base = np.load(os.path.join(PLM, 'aupr', 'comp.npz'))
    print('check composition: median AUC %.4f (paper 0.6045), median AUPR %.4f vs stored %.4f' % (np.median(auc['comp']), np.median(ap['comp']), np.median(base['point'])), flush=True)
    row = {'patterns': int(keep.sum()), 'median_auc': float(np.median(auc['motif'])), 'median_auc_comp': float(np.median(auc['comp'])), 'gain_auc': float((auc['motif'] - auc['comp']).mean()),
           'gain_auc_lo': float(np.percentile(d.mean(1), 2.5)), 'gain_auc_hi': float(np.percentile(d.mean(1), 97.5)), 'terms_auc_at_least_0.7': int((auc['motif'] >= 0.7).sum()),
           'terms_gain_ci_above_zero': int((np.percentile(d, 2.5, axis=0) > 0).sum()), 'terms_gain_above_0.02': int(((auc['motif'] - auc['comp']) > 0.02).sum()),
           'median_aupr': float(np.median(ap['motif'])), 'gain_aupr': float((ap['motif'] - ap['comp']).mean()), 'gain_aupr_lo': float(np.percentile(da.mean(1), 2.5)),
           'gain_aupr_hi': float(np.percentile(da.mean(1), 97.5)), 'gain_auc_scrambled_copy': float((auc['motif_scr'] - auc['comp']).mean())}
    R = pd.DataFrame([row])
    R.to_csv(os.path.join(PLM, 'summary_motifs.csv'), index=False)
    pd.DataFrame({'id': T.id, 'name': T.name, 'auc_comp': auc['comp'], 'auc_motif': auc['motif'], 'auc_motif_scrambled_copy': auc['motif_scr'], 'aupr_comp': ap['comp'],
                  'aupr_motif': ap['motif']}).to_csv(
        os.path.join(PLM, 'motif_per_term.csv'), index=False)
    pd.set_option('display.width', 200)
    print(R.round(4).T.to_string(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--motifs', required=True)
    run(ap.parse_args().motifs)
