"""
region-level function labels from UniProt feature annotations, to test the composition and language-model analysis on
labels that belong to the sequence stretch itself and not to the whole protein.

Labels of each of the 20,718 regions (feature overlaps a region by at least 80 percent of a short feature, or by at least 10 residues or half of a long one):
  motif classes        short linear motifs annotated in UniProt (nuclear localization signal, nuclear export signal, PDZ-binding, SH3-binding, 9aaTAD and
                       others), grouped by their description, kept if at least 40 regions carry them
  interaction regions  'Interaction with ...' and 'Required for ...' regions, and binding regions grouped by description (calmodulin, actin, DNA ...)
  modified residues    at least 3 phosphosites, an acetyl-lysine, a methyl-arginine, a ubiquitin or SUMO cross-link
Folded content marker (not an outcome): the region overlaps an annotated domain, zinc finger, DNA-binding domain, coiled coil or repeat by at least 10 residues.
The same probes as before (composition, plus the ESM-2 embedding of the real sequence, plus the embedding of a scramble as control) are evaluated overall and
separately for regions with and without a folded marker.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/pilot_idr_labels.py [--size 8M]
Needs external/uniprot_features/human_features.tsv.gz and the outputs of pilot_plm.py. Writes <results_root>/pilot_composition/idr_labels/.
"""
import argparse
import collections
import importlib.util
import json
import os
import re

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
OUT = os.path.join(P.OUT, 'idr_labels')
FEAT = os.path.join(P.EXT, 'uniprot_features', 'human_features.tsv.gz')
TYPES = ('MOTIF', 'REGION', 'COMPBIAS', 'REPEAT', 'ZN_FING', 'DNA_BIND', 'COILED', 'BINDING', 'MOD_RES', 'CARBOHYD', 'LIPID', 'CROSSLNK', 'DOMAIN')
COLS = {'Motif': 'MOTIF', 'Region': 'REGION', 'Compositional bias': 'COMPBIAS', 'Repeat': 'REPEAT', 'Zinc finger': 'ZN_FING', 'DNA binding': 'DNA_BIND',
        'Coiled coil': 'COILED', 'Binding site': 'BINDING', 'Modified residue': 'MOD_RES', 'Glycosylation': 'CARBOHYD', 'Lipidation': 'LIPID',
        'Cross-link': 'CROSSLNK', 'Domain [FT]': 'DOMAIN'}
PAT = re.compile(r'(' + '|'.join(TYPES) + r') ([<>?\d.]+)(?:; (.*?))?(?=; (?:' + '|'.join(TYPES) + r') [<>?\d.]+(?:;|$)|$)', re.S)


def parse_features():
    d = pd.read_csv(FEAT, sep='\t')
    feats = collections.defaultdict(list)
    for col, ty in COLS.items():
        for acc, cell in zip(d.Entry, d[col]):
            if not isinstance(cell, str):
                continue
            for m in PAT.finditer(cell):
                pos = re.sub(r'[<>?]', '', m.group(2))
                if not pos or pos == '.':
                    continue
                a, b = (pos.split('..') + [pos])[:2] if '..' in pos else (pos, pos)
                try:
                    s, e = int(a), int(b)
                except ValueError:
                    continue
                note = re.search(r'/note="([^"]*)"', m.group(3) or '')
                feats[acc].append((ty, s, e, re.sub(r'\s*\{.*', '', note.group(1)) if note else ''))
    return feats


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def norm_motif(t):
    t = re.sub(r'\s*\(.*?\)', '', t.lower()).strip()
    t = re.sub(r'\s*\d+$', '', t)
    if 'nuclear localization' in t:
        return 'nuclear localization signal'
    if 'nuclear export' in t:
        return 'nuclear export signal'
    if 'lxxll' in t:
        return 'LXXLL motif'
    return t


def norm_binding(t):
    m = re.match(r'(.*?)-?binding', t.lower())
    return (m.group(1) + '-binding').strip('- ') if m and m.group(1) and len(m.group(1)) < 25 else None


def build_labels(min_pos=40):
    os.makedirs(OUT, exist_ok=True)
    A, _, _ = P.load()
    reg = pd.read_csv(os.path.join(P.K, 'regions', 'regions.tsv'), sep='\t', usecols=['name', 'start', 'end']).set_index('name').loc[A.name]
    feats = parse_features()
    lab = collections.defaultdict(lambda: np.zeros(len(A), bool))
    folded = np.zeros(len(A), bool)
    for i, (name, acc, s, e) in enumerate(zip(A.name, A.accession, reg.start, reg.end)):
        phos = ac = me = ub = 0
        for ty, f0, f1, note in feats.get(acc, ()):
            L = f1 - f0 + 1
            ov = overlap(s, e, f0, f1)
            if ty in ('DOMAIN', 'ZN_FING', 'DNA_BIND', 'COILED', 'REPEAT') and ov >= 10:
                folded[i] = True
            if ty == 'MOTIF' and ov >= 0.8 * L:
                lab['motif: ' + norm_motif(note)][i] = True
            elif ty == 'REGION' and note != 'Disordered' and ov >= min(10, 0.5 * L):
                if note.startswith('Interaction with') or note.startswith('Required for'):
                    lab['region: interaction or required-for'][i] = True
                b = norm_binding(note) if not note.startswith(('Interaction', 'Required')) else None
                if b:
                    lab['region: ' + b][i] = True
            elif ty == 'MOD_RES' and s <= f0 <= e:
                n = note.lower()
                phos += n.startswith('phospho')
                ac += 'acetyl' in n
                me += 'methyl' in n and 'arginine' in n
            elif ty == 'CROSSLNK' and s <= f0 <= e and 'isopeptide' in note.lower():
                ub += 1
        if phos >= 3:
            lab['ptm: at least 3 phosphosites'][i] = True
        if ac >= 1:
            lab['ptm: acetyl-lysine'][i] = True
        if me >= 1:
            lab['ptm: methyl-arginine'][i] = True
        if ub >= 1:
            lab['ptm: ubiquitin or SUMO cross-link'][i] = True
    keep = sorted(k for k, v in lab.items() if min_pos <= v.sum() <= len(A) - min_pos)
    Y = np.stack([lab[k] for k in keep], axis=1)
    pd.DataFrame({'label': keep, 'regions': Y.sum(0), 'proteins': [A.accession[Y[:, j]].nunique() for j in range(len(keep))]}).to_csv(os.path.join(OUT, 'labels.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, 'labels.npz'), Y=Y, folded=folded)
    print('labels kept:', len(keep), '| regions with a folded marker: %d of %d' % (folded.sum(), len(A)), flush=True)
    print(pd.read_csv(os.path.join(OUT, 'labels.csv')).to_string(index=False), flush=True)
    return A, Y, np.array(keep), folded


def run(size='8M', draws=100):
    A, Y, names, folded = build_labels()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    emb = {t: np.load(os.path.join(P.OUT, 'plm', f'esm2_{size}_{t}.npz'))['last'] for t in ('real', 'scr')}
    sets = {'comp': comp, 'plm': np.hstack([comp, emb['real']]), 'plm_scr': np.hstack([comp, emb['scr']])}
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    S = {nm: P.oof_scores(X, Y, folds, 'logit', C=0.1) for nm, X in sets.items()}
    rows = []
    for sname, mask in (('all regions', np.ones(len(A), bool)), ('no folded marker', ~folded), ('folded marker', folded)):
        ind = mask.astype(float)[None, :]
        ok = (Y & mask[:, None]).sum(0) >= 25
        if ok.sum() < 3:
            continue
        pt = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], ind)[0] for nm in S}
        bs = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], W * ind) for nm in S}
        for lab, a, b in (('plm minus comp', 'plm', 'comp'), ('plm minus scrambled control', 'plm', 'plm_scr')):
            d, dd = bs[a] - bs[b], pt[a] - pt[b]
            rows.append({'stratum': sname, 'regions': int(mask.sum()), 'labels': int(ok.sum()), 'comparison': lab, 'mean_gain': float(dd.mean()),
                         'ci_lo': float(np.percentile(d.mean(1), 2.5)), 'ci_hi': float(np.percentile(d.mean(1), 97.5)), 'median_auc_comp': float(np.median(pt['comp'])),
                         'median_auc_plm': float(np.median(pt['plm']))})
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print(R.round(4).to_string(index=False), flush=True)
    R.to_csv(os.path.join(OUT, f'summary_idr_labels_{size}.csv'), index=False)
    ones = np.ones((1, len(A)))
    per = pd.DataFrame({'label': names, 'regions': Y.sum(0)})
    for nm in S:
        per[f'auc_{nm}'] = P.weighted_auc(S[nm], Y, ones)[0]
    per['gain'] = per.auc_plm - per.auc_comp
    bs_all = {nm: P.weighted_auc(S[nm], Y, W) for nm in ('comp', 'plm')}   # 95 percent interval of the gain per label, bootstrap over protein clusters
    dgain = bs_all['plm'] - bs_all['comp']
    per['gain_ci_lo'], per['gain_ci_hi'] = np.percentile(dgain, 2.5, axis=0), np.percentile(dgain, 97.5, axis=0)
    per['gain_vs_scr'] = per.auc_plm - per.auc_plm_scr
    per.to_csv(os.path.join(OUT, f'per_label_{size}.csv'), index=False)
    print('\nper label (probe AUC out of fold)')
    print(per.sort_values('gain', ascending=False).round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='8M')
    run(ap.parse_args().size)
