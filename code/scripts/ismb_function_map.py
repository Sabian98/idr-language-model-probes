"""
Out-of-fold scores and derived tables for the function-class figures of the ISMB paper, in the manner of the protein-level GO prediction analysis of a recent map of the human IDR-ome (Pritisanac et al., PNAS 2026).

For composition and for the ProtT5 embedding (with composition) the probes are those of the AUC analysis (logistic regression, C = 0.1, folds grouped by protein cluster). From the out-of-fold scores of the 379 terms it derives
  AUC and the positive predictive value (PPV) of every term, with PPV taken at the threshold that maximizes the geometric mean of sensitivity and specificity (the G-mean point of the ROC curve), as in the protein-level
  reliability criterion of Pritisanac et al. (AUC >= 0.7 and PPV >= 0.35). The precision at a false positive rate of 1 percent is kept as ppv1
  receiver operating characteristic curves of terms chosen by a fixed rule (percentiles of the ProtT5 AUC among terms with at least 500 regions)
  the known and new predictions at that threshold, where a region above the threshold counts as known when its protein carries the term and as new otherwise
  the coefficients of the composition probe on all regions, for the heat map of composition signatures

    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_function_map.py
Writes <results_root>/pilot_composition/plm/function_map/{oof_comp,oof_prott5}.npz, terms_function_map.csv, roc_selected.npz and composition_coefficients.csv.
"""
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load_mod('pilot_composition_patterning')
PL = load_mod('pilot_plm')
OUT = os.path.join(P.OUT, 'plm', 'function_map')
FPR = 0.01


def operating_point(s, y):
    """Threshold at a false positive rate of FPR, true positive rate, precision, known and new counts."""
    t = np.quantile(s[~y], 1 - FPR)
    above = s > t
    tp, fp = int((above & y).sum()), int((above & ~y).sum())
    return t, tp / y.sum(), (tp / (tp + fp) if tp + fp else np.nan), tp, fp


def main():
    A, Y, T = P.load()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    os.makedirs(OUT, exist_ok=True)
    sets = {'comp': lambda: comp, 'prott5': lambda: np.hstack([comp, np.load(os.path.join(P.OUT, 'plm', f'{PL.PREFIX["prott5"]}_real.npz'))['last'].astype(np.float32)])}
    S = {}
    for nm, make in sets.items():
        path = os.path.join(OUT, f'oof_{nm}.npz')
        if os.path.exists(path):
            S[nm] = np.load(path)['s']
        else:
            S[nm] = P.oof_scores(make(), Y, folds, 'logit', C=0.1).astype(np.float32)
            np.savez(path, s=S[nm])
        print(nm, 'scores ready', S[nm].shape, flush=True)
    rows = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        r = {'id': T.id.iloc[j], 'name': T.name.iloc[j], 'domain': T.domain.iloc[j], 'n_regions': int(y.sum())}
        for nm in S:
            t, tpr, ppv1, tp, fp = operating_point(S[nm][:, j], y)
            fpr_, tpr_, _ = roc_curve(y, S[nm][:, j])
            k = int(np.argmax(np.sqrt(tpr_ * (1 - fpr_))))
            tpg, fpg = tpr_[k] * y.sum(), fpr_[k] * (~y).sum()
            r.update({f'auc_{nm}': roc_auc_score(y, S[nm][:, j]), f'tpr_{nm}': tpr, f'ppv1_{nm}': ppv1, f'ppv_{nm}': (tpg / (tpg + fpg) if tpg + fpg else np.nan), f'known_{nm}': tp, f'new_{nm}': fp})
        rows.append(r)
    R = pd.DataFrame(rows)
    for nm in S:
        R[f'reliable_{nm}'] = (R[f'auc_{nm}'] >= 0.7) & (R[f'ppv_{nm}'] >= 0.35)
    R.to_csv(os.path.join(OUT, 'terms_function_map.csv'), index=False)
    print('terms with AUC >= 0.7 and PPV >= 0.35:', {nm: int(R[f'reliable_{nm}'].sum()) for nm in S}, '| AUC >= 0.7:', {nm: int((R[f'auc_{nm}'] >= 0.7).sum()) for nm in S}, flush=True)
    # terms for the ROC panel, by a rule that does not look at the curves
    pool = R[R.n_regions >= 500].sort_values('auc_prott5').reset_index()
    pick = [pool.loc[int(round(q * (len(pool) - 1))), 'index'] for q in (0.95, 0.75, 0.5, 0.25, 0.05)]
    roc = {}
    for j in pick:
        for nm in S:
            fpr, tpr, _ = roc_curve(Y[:, j], S[nm][:, j])
            k = np.unique(np.round(np.linspace(0, len(fpr) - 1, 300)).astype(int))
            roc[f'{j}_{nm}_fpr'], roc[f'{j}_{nm}_tpr'] = fpr[k], tpr[k]
    np.savez(os.path.join(OUT, 'roc_selected.npz'), terms=np.array(pick), **roc)
    print('ROC terms:', [(int(j), R.name.iloc[j], round(R.auc_prott5.iloc[j], 3)) for j in pick], flush=True)
    # composition coefficients on all regions, per standardized residue fraction
    sc = StandardScaler().fit(comp)
    Xs = sc.transform(comp)
    coef = np.zeros((Y.shape[1], 20))
    for j in range(Y.shape[1]):
        coef[j] = LogisticRegression(C=0.1, max_iter=2000).fit(Xs, Y[:, j]).coef_[0][:20]
    pd.DataFrame(coef, columns=list(P.AA)).assign(id=T.id.to_numpy(), name=T.name.to_numpy()).to_csv(os.path.join(OUT, 'composition_coefficients.csv'), index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
