"""
Gains of the shallow and deep probes over composition, from the out-of-fold scores of the GAIVI_PLM_DEEP stage.

Copy the stage output (oof_*.npz, without partial/ and logs/) into <results_root>/pilot_composition/plm/deep/ and run

    ~/miniforge3/envs/iclr_arms/bin/python scripts/plm_deep_analysis.py

It uses the same labels, the same GroupKFold(5) over protein clusters and the same cluster bootstrap (100 draws, seed 7) as pilot_plm.py, so the numbers
sit next to those of the logistic probes. For each network (shallow, deep) and model, the AUC of a term is the mean over seeds of the pooled
out-of-fold AUC, and the gain is the mean over the 379 terms. Rows:
  over_logit_comp      embedding probe with composition minus the logistic regression on composition (the reference of the paper)
  over_same_comp_net   embedding probe minus the same network on composition alone (removes the effect of a bigger head)
  over_scrambled       real sequence minus its scrambled copy under the same probe (order beyond composition)
  over_random_weights  pretrained model minus the same architecture with random weights (ESM-2 8M only)
  deep_minus_shallow   deep probe minus shallow probe on the same input
Writes summary_deep.csv and summary_deep.json in the same folder.
"""
import importlib.util
import json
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
DEEP = os.environ.get('DEEP_DIR', os.path.join(P.OUT, 'plm', 'deep'))


def main(draws=100):
    A, Y, T = P.load()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    ones = np.ones((1, len(A)))

    def auc_of(S):
        return P.weighted_auc(S, Y, ones)[0], P.weighted_auc(S, Y, W)

    A_ = {}   # name -> (point AUC per term, bootstrap AUC draws x terms)
    A_['logit_comp'] = auc_of(P.oof_scores(comp, Y, folds, 'logit', C=0.1))
    print('logistic composition: mean AUC %.4f' % A_['logit_comp'][0].mean(), flush=True)
    for fn in sorted(os.listdir(DEEP)):
        if not (fn.startswith('oof_') and fn.endswith('.npz')) or fn.startswith('._'):
            continue
        z = np.load(os.path.join(DEEP, fn))
        S = z['scores']
        assert S.shape[1:] == Y.shape and np.isfinite(S).all(), f'{fn}: scores do not cover all regions and terms'
        pts, bss = zip(*[auc_of(S[s]) for s in range(S.shape[0])])
        A_[fn[4:-4]] = (np.mean(pts, 0), np.mean(bss, 0))
        print(fn[4:-4], 'seeds', S.shape[0], 'mean AUC %.4f' % A_[fn[4:-4]][0].mean(), 'best epochs (min, median, max)',
              int(z['best_epoch'].min()), int(np.median(z['best_epoch'])), int(z['best_epoch'].max()), flush=True)

    def row(label, probe, model, a, b):
        if a not in A_ or b not in A_:
            return None
        d_pt = A_[a][0] - A_[b][0]
        d_bs = (A_[a][1] - A_[b][1]).mean(1)
        lo, hi = np.percentile(d_bs, [2.5, 97.5])
        return {'comparison': label, 'probe': probe, 'model': model, 'gain': float(d_pt.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi),
                'terms_ci_above_zero': int((np.percentile(A_[a][1] - A_[b][1], 2.5, axis=0) > 0).sum()),
                'terms_auc_ge_0.7': int((A_[a][0] >= 0.7).sum()), 'mean_auc': float(A_[a][0].mean())}

    rows = []
    for model in ('esm2_8M', 'esm2_150M'):
        for probe in ('shallow', 'deep'):
            real, scr = f'{model}_real_{probe}_embcomp', f'{model}_scr_{probe}_embcomp'
            cnet = f'none_none_{probe}_comp'
            rows += [row('over_logit_comp', probe, model, real, 'logit_comp'), row('over_same_comp_net', probe, model, real, cnet),
                     row('over_scrambled', probe, model, real, scr)]
            if model == 'esm2_8M':
                rows.append(row('over_random_weights', probe, model, real, f'esm2_8M_randinit_real_{probe}_embcomp'))
        rows.append(row('deep_minus_shallow', 'deep-shallow', model, f'{model}_real_deep_embcomp', f'{model}_real_shallow_embcomp'))
    rows = [r for r in rows if r]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DEEP, 'summary_deep.csv'), index=False)
    json.dump(rows, open(os.path.join(DEEP, 'summary_deep.json'), 'w'), indent=1)
    print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
