"""
Area under the precision-recall curve (AUPR) of every feature set of the ISMB paper, with the same probes, folds and cluster bootstrap as the AUC analysis, as a complement for imbalanced labels.

Probes are the logistic regressions of pilot_composition_patterning.oof_scores (C = 0.1, folds grouped by mmseqs protein cluster). AUPR is the average precision of the out-of-fold scores of each of
the 379 terms. The bootstrap resamples whole protein clusters (100 draws, the same seed as the AUC analysis) and gives a 95 percent interval for the mean gain over composition.
Each feature set is stored when finished, so an interrupted run resumes.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_aupr.py [--sets comp length nard ... esm2_8M ...] [--max-terms N]
Writes <results_root>/pilot_composition/plm/aupr/<set>.npz and plm/summary_aupr.csv and plm/aupr_per_term.csv.
"""
import argparse
import importlib.util
import os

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
PL = load_mod('pilot_plm')
PLM = os.path.join(P.OUT, 'plm')
STORE = os.path.join(PLM, 'aupr')
HAND = ('nard', 'dip8', 'dip20', 'patch', 'period', 'allord')
MODELS = (('esm2_8M', '8M'), ('esm2_35M', '35M'), ('esm2_150M', '150M'), ('esm2_650M', '650M'), ('prott5', 'prott5'))
ALL = ('length', 'comp') + HAND + tuple(m[0] for m in MODELS)


def weighted_ap(S, Y, W):
    """Average precision of every term for every bootstrap weight vector. S, Y are (regions x terms), W is (draws x regions). Returns (draws x terms)."""
    out = np.zeros((W.shape[0], S.shape[1]))
    for j in range(S.shape[1]):
        o = np.argsort(-S[:, j], kind='stable')
        y, w = Y[o, j].astype(float), W[:, o]
        cw, cwp = np.cumsum(w, axis=1), np.cumsum(w * y, axis=1)
        out[:, j] = (w * y * cwp / np.maximum(cw, 1e-12)).sum(1) / (w * y).sum(1)   # cw is zero only where the weights of the leading regions are zero
    return out


def feature_sets(A, comp):
    cache = dict(np.load(os.path.join(P.OUT, 'order_features_real.npz')))
    nard = pd.read_csv(os.path.join(P.OUT, 'pattern_z_real.csv')).drop(columns='name').to_numpy()
    fam = {'nard': nard, 'dip8': cache['dip8'], 'dip20': cache['dip20'], 'patch': cache['patch'], 'period': cache['period']}
    fam['allord'] = np.hstack([fam[k] for k in ('nard', 'dip8', 'patch', 'period')])
    sets = {'length': P.log_len(A), 'comp': comp}
    for k in HAND:
        sets[k] = np.hstack([comp, fam[k]])
    for pre, size in MODELS:
        sets[pre] = lambda pre=pre, size=size: np.hstack([comp, np.load(os.path.join(PLM, f'{PL.PREFIX[size]}_real.npz'))['last'].astype(np.float32)])
    return sets


def run(names, max_terms):
    A, Y, T = P.load()
    if max_terms:
        Y, T = Y[:, :max_terms], T.iloc[:max_terms]
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(100)]).astype(float)
    sets = feature_sets(A, comp)
    os.makedirs(STORE, exist_ok=True)
    tag = '_smoke' if max_terms else ''
    for nm in names:
        path = os.path.join(STORE, f'{nm}{tag}.npz')
        if os.path.exists(path):
            print(nm, 'already done', flush=True)
            continue
        X = sets[nm]() if callable(sets[nm]) else sets[nm]
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        point = np.array([average_precision_score(Y[:, j], S[:, j]) for j in range(Y.shape[1])])
        boot = weighted_ap(S, Y, W)
        np.savez(path, point=point, boot=boot)
        print(f'{nm}: median AUPR {np.median(point):.4f}, mean {point.mean():.4f}', flush=True)
    # aggregate
    if not os.path.exists(os.path.join(STORE, f'comp{tag}.npz')):
        return
    base = np.load(os.path.join(STORE, f'comp{tag}.npz'))
    rows, per = [], {'id': T.id.to_numpy(), 'name': T.name.to_numpy()}
    for nm in ALL:
        f = os.path.join(STORE, f'{nm}{tag}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f)
        per[f'aupr_{nm}'] = z['point']
        d = z['boot'] - base['boot']
        mean_d = d.mean(1)
        rows.append({'feature_set': nm, 'median_aupr': float(np.median(z['point'])), 'mean_aupr': float(z['point'].mean()), 'gain_over_composition': float((z['point'] - base['point']).mean()),
                     'gain_ci_lo': float(np.percentile(mean_d, 2.5)), 'gain_ci_hi': float(np.percentile(mean_d, 97.5)),
                     'terms_ci_above_zero': int((np.percentile(d, 2.5, axis=0) > 0).sum()), 'terms': int(d.shape[1])})
    pd.DataFrame(rows).to_csv(os.path.join(PLM, f'summary_aupr{tag}.csv'), index=False)
    pd.DataFrame(per).to_csv(os.path.join(PLM, f'aupr_per_term{tag}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='*', default=None)
    ap.add_argument('--max-terms', type=int, default=0)
    a = ap.parse_args()
    run(a.sets or list(ALL), a.max_terms)
