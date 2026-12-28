"""
does the language-model gain survive a control for folded versus disordered sequence?

Two worries. (1) The regions come from a disorder predictor, so some may hold ordered islands (zinc fingers, helices) that a language model recognizes as
domains and that composition cannot see. (2) The labels are protein-level, so a region can carry the function of a mostly folded protein.
The control has three parts, all with the same linear probes, folds grouped by mmseqs cluster and cluster bootstrap as before:
  adjusted baseline   composition plus disorder features (mean score, share of residues above 0.5 and 0.8, longest ordered run, protein length,
                      protein share predicted disordered, number of regions of the protein; AIUPred scores if present) against composition plus
                      disorder features plus the ESM-2 embedding of the real sequence, with the scrambled embedding as the control
  confident subset    the gain evaluated only on regions that are strongly disordered (every score above 0.5 in metapredict, no ordered run of more than
                      5 residues, and AIUPred mean above 0.7 if present) against all other regions
  protein context     the gain for regions of mostly disordered proteins (more than 80 percent of residues predicted disordered) against the rest

    ~/miniforge3/envs/iclr_arms/bin/python scripts/pilot_disorder_control.py [--size 8M]
Needs the outputs of pilot_plm.py and pilot_disorder_scores.py. Writes <results_root>/pilot_composition/disorder/summary_control*.csv.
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
PL = load_mod('pilot_plm')   # PL.PREFIX maps the model name (8M, 35M, 150M, 650M, prott5) to its embedding file prefix
DIS = os.path.join(P.OUT, 'disorder')
PLM = os.path.join(P.OUT, 'plm')


def run(size='8M', draws=100, min_pos=30):
    A, Y, T = P.load()
    names = A.name.tolist()
    meta = pd.read_csv(os.path.join(DIS, 'meta_regions.csv')).set_index('name').loc[names]
    feats = pd.DataFrame({'meta_mean': meta['mean'], 'meta_min': meta['min'], 'meta_gt05': meta.frac_gt05, 'meta_gt08': meta.frac_gt08,
                          'meta_run': meta.longest_ordered_run, 'prot_loglen': np.log(meta.protein_length), 'prot_frac_dis': meta.protein_frac_disordered,
                          'prot_n_regions': meta.n_regions_in_protein})
    ai_path = os.path.join(DIS, 'aiupred_regions.csv')
    have_ai = os.path.exists(ai_path)
    if have_ai:
        ai = pd.read_csv(ai_path).set_index('name').loc[names]
        for c in ('mean', 'frac_gt05', 'frac_gt08', 'longest_ordered_run'):
            feats[f'ai_{c}'] = ai[c]
    print('disorder features:', list(feats.columns), '| AIUPred', 'included' if have_ai else 'not available yet', flush=True)
    D = feats.to_numpy(float)
    confident = (meta.frac_gt05.to_numpy() >= 0.999) & (meta.longest_ordered_run.to_numpy() <= 5)
    if have_ai:
        confident &= ai['mean'].to_numpy() > 0.7
    mostly_dis = meta.protein_frac_disordered.to_numpy() > 0.8
    print('confidently disordered regions: %d of %d | regions of mostly disordered proteins: %d' % (confident.sum(), len(A), mostly_dis.sum()), flush=True)
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    emb = {t: dict(np.load(os.path.join(PLM, f'{PL.PREFIX[size]}_{t}.npz')))['last'] for t in ('real', 'scr')}
    sets = {'comp': comp, 'comp_dis': np.hstack([comp, D]), 'plm': np.hstack([comp, emb['real']]), 'plm_scr': np.hstack([comp, emb['scr']]),
            'plm_dis': np.hstack([comp, D, emb['real']]), 'plm_dis_scr': np.hstack([comp, D, emb['scr']])}
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    S = {}
    for nm, X in sets.items():
        S[nm] = P.oof_scores(X, Y, folds, 'logit', C=0.1)
        print('probe', nm, 'done', flush=True)
    rows = []
    strata = {'all regions': np.ones(len(A), bool), 'confidently disordered': confident, 'other regions': ~confident,
              'mostly disordered proteins': mostly_dis, 'other proteins': ~mostly_dis}
    for sname, mask in strata.items():
        ind = mask.astype(float)[None, :]
        npos = (Y & mask[:, None]).sum(0)
        ok = npos >= min_pos
        if ok.sum() < 20:
            continue
        pt = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], ind)[0] for nm in S}
        bs = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], W * ind) for nm in S}
        for lab, a, b in (('plm minus comp', 'plm', 'comp'), ('plm minus scrambled control', 'plm', 'plm_scr'), ('comp+disorder minus comp', 'comp_dis', 'comp'),
                          ('plm+disorder minus comp+disorder', 'plm_dis', 'comp_dis'), ('plm+disorder minus its scrambled control', 'plm_dis', 'plm_dis_scr')):
            d = bs[a] - bs[b]
            dd = pt[a] - pt[b]
            rows.append({'stratum': sname, 'regions': int(mask.sum()), 'terms': int(ok.sum()), 'comparison': lab, 'mean_gain': float(dd.mean()),
                         'ci_lo': float(np.percentile(d.mean(1), 2.5)), 'ci_hi': float(np.percentile(d.mean(1), 97.5)),
                         'median_auc_a': float(np.median(pt[a])), 'median_auc_b': float(np.median(pt[b]))})
    R = pd.DataFrame(rows)
    suf = ('_ai' if have_ai else '') + ('' if size == '8M' else f'_{size}')
    R.to_csv(os.path.join(DIS, f'summary_control{suf}.csv'), index=False)
    pd.set_option('display.width', 220)
    print(R.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='8M')
    run(ap.parse_args().size)
