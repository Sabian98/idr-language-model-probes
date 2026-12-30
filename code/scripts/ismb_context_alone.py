"""
How much of the function class of a region can be read from the protein around it? Gene Ontology terms belong to whole proteins, so a few crude numbers
that describe the protein may predict them without any information from the sequence of the region.

The same linear probes, folds grouped by protein cluster and cluster bootstrap (100 draws, seed 7) as in the other scripts, on
  Region length         logarithm of the region length (1 feature)
  Composition           20 residue fractions and the logarithm of the region length (21)
  Protein-level numbers logarithm of protein length, share of the protein predicted disordered, number of regions in the protein (3)
  Region disorder       metapredict mean, minimum, shares above 0.5 and above 0.8, longest ordered run (5)
  Protein context       the eight numbers together (8), the features that the adjustment of the paper adds to composition
and, with the embedding of ESM-2 with 150 million parameters (last layer, 640 numbers),
  Composition + protein context            composition and the eight numbers (29)
  Composition + ESM-2 150M                 composition and the embedding (661)
  Composition + protein context + ESM-2 150M   all three (669)
Writes <results_root>/pilot_composition/disorder/summary_context_alone.csv (median and mean AUC over the 379 terms, 95 percent interval of the median,
terms with an AUC of at least 0.7) and auc_context_alone.csv (AUC of every term).

    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_context_alone.py
Needs disorder/meta_regions.csv (pilot_disorder_scores.py).
"""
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
DIS = os.path.join(P.OUT, 'disorder')


def main(draws=100):
    A, Y, T = P.load()
    meta = pd.read_csv(os.path.join(DIS, 'meta_regions.csv')).set_index('name').loc[A.name.tolist()]
    f = pd.DataFrame({'meta_mean': meta['mean'], 'meta_min': meta['min'], 'meta_gt05': meta.frac_gt05, 'meta_gt08': meta.frac_gt08, 'meta_run': meta.longest_ordered_run,
                      'prot_loglen': np.log(meta.protein_length), 'prot_frac_dis': meta.protein_frac_disordered, 'prot_n_regions': meta.n_regions_in_protein})
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    ones = np.ones((1, len(A)))
    sets = {'Region length': P.log_len(A), 'Composition': comp, 'Protein-level numbers': f[['prot_loglen', 'prot_frac_dis', 'prot_n_regions']].to_numpy(float),
            'Region disorder': f[['meta_mean', 'meta_min', 'meta_gt05', 'meta_gt08', 'meta_run']].to_numpy(float), 'Protein context': f.to_numpy(float)}
    emb = np.load(os.path.join(P.OUT, 'plm', 'esm2_150M_real.npz'))['last'].astype(np.float32)
    sets['Composition + protein context'] = np.hstack([comp, f.to_numpy(float)])
    sets['Composition + ESM-2 150M'] = np.hstack([comp, emb])
    sets['Composition + protein context + ESM-2 150M'] = np.hstack([comp, f.to_numpy(float), emb])
    rows, per = [], {'term': T.name.values}
    for nm, X in sets.items():
        S = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        a = P.weighted_auc(S, Y, ones)[0]
        b = P.weighted_auc(S, Y, W)
        med = np.median(b, axis=1)
        per[nm] = a
        rows.append({'feature_set': nm, 'features': X.shape[1], 'median_auc': float(np.median(a)), 'median_ci_lo': float(np.percentile(med, 2.5)), 'median_ci_hi': float(np.percentile(med, 97.5)),
                     'mean_auc': float(a.mean()), 'terms_auc_at_least_0.7': int((a >= 0.7).sum())})
        print(nm, 'median AUC %.4f (%.4f, %.4f)' % (rows[-1]['median_auc'], rows[-1]['median_ci_lo'], rows[-1]['median_ci_hi']), 'mean %.4f' % a.mean(), 'terms >= 0.7:', rows[-1]['terms_auc_at_least_0.7'], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DIS, 'summary_context_alone.csv'), index=False)
    pd.DataFrame(per).to_csv(os.path.join(DIS, 'auc_context_alone.csv'), index=False)


if __name__ == '__main__':
    main()
