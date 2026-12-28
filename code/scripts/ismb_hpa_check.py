"""
ISMB paper: do the language-model predictions for proteins that lack a Gene Ontology term agree with independent localization data? Among the proteins that UniProt does not
annotate with a compartment term, the Human Protein Atlas (antibody imaging) still places some in that compartment. If a probe picks up real biology, such proteins should score
higher than the others. For every compartment term of the reliable set of the ProtT5 probe, the out-of-fold score of a protein is the highest score of its regions, and the AUC of
that score for the Atlas localization is computed among the proteins without the term, for composition and for the ProtT5 embedding (cluster bootstrap over protein clusters).
A second view takes the proteins with a region above the threshold that passes 1 percent of the regions of proteins without the term and compares their Atlas share with the rest.
    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_hpa_check.py --hpa /path/to/subcellular_location.tsv
The Atlas file (subcellular_location.tsv of proteinatlas.org) is not shipped with this repository. Needs the outputs of ismb_function_map.py.
Writes <results_root>/pilot_composition/plm/hpa_check.csv.
"""
import argparse
import importlib.util
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load_mod('pilot_composition_patterning')
PLM = os.path.join(P.OUT, 'plm')


def run(hpa_path, draws=200):
    A, Y, T = P.load()
    fm = pd.read_csv(os.path.join(PLM, 'function_map', 'terms_function_map.csv'))
    S = {k: np.load(os.path.join(PLM, 'function_map', f'oof_{k}.npz'))['s'] for k in ('comp', 'prott5')}
    terms = P.read_obo(os.path.join(P.EXT, 'go', 'go-basic.obo'))
    memo = {}
    ann = pd.read_csv(os.path.join(P.EXT, 'uniprot', 'human_proteome_annotations.tsv.gz'), sep='\t')[['Entry', 'Gene Names (primary)']].dropna()
    in_set = set(A.accession)
    ann = ann[ann.Entry.isin(in_set)]
    gene2acc = ann.groupby('Gene Names (primary)').Entry.apply(list).to_dict()
    hpa = pd.read_csv(hpa_path, sep='\t')
    acc_go = {}
    for _, r in hpa.iterrows():
        gos = set(re.findall(r'GO:\d{7}', str(r['GO id'])))
        for acc in gene2acc.get(r['Gene name'], []):
            acc_go.setdefault(acc, set()).update(gos)
    anc = {acc: set().union(*[P.ancestors(g, terms, memo) for g in gos]) if gos else set() for acc, gos in acc_go.items()}
    print('HPA genes %d | proteins of the analysis with Atlas data %d of %d' % (len(hpa), len(anc), A.accession.nunique()), flush=True)
    prot = pd.Index(sorted(in_set))
    idx = prot.get_indexer(A.accession)
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster.reindex(prot).to_numpy()
    u, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(7)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    tid = {t: j for j, t in enumerate(T.id)}
    rows = []
    sel = fm[fm.reliable_prott5 & (fm.domain == 'Cellular component')]
    for _, t in sel.iterrows():
        j = tid[t.id]
        y_reg = Y[:, j]
        y_prot = np.zeros(len(prot), bool)
        np.maximum.at(y_prot, idx, y_reg)
        have = np.array([a in anc for a in prot])
        pos = np.array([t.id in anc.get(a, ()) for a in prot])
        use = have & ~y_prot
        n_use, n_pos = int(use.sum()), int((use & pos).sum())
        row = {'id': t.id, 'name': t['name'], 'proteins_without_term_with_atlas_data': n_use, 'atlas_positive': n_pos, 'atlas_share': n_pos / max(n_use, 1)}
        if n_pos < 30 or n_use - n_pos < 30:
            rows.append(row)
            continue
        sc = {}
        for k in S:
            s = np.full(len(prot), -np.inf)
            np.maximum.at(s, idx, S[k][:, j].astype(float))
            sc[k] = s
        for k in S:
            row[f'auc_{k}'] = roc_auc_score(pos[use], sc[k][use])
        diffs = []
        for w in W:
            wu = w[use]
            o = np.argsort(sc['prott5'][use])
            ds = []
            for k in S:
                ss = sc[k][use]
                oo = np.argsort(ss, kind='stable')
                y, ww = pos[use][oo].astype(float), wu[oo]
                neg_below = np.cumsum(ww * (1 - y))
                ds.append((ww * y * neg_below).sum() / ((ww * y).sum() * (ww * (1 - y)).sum()))
            diffs.append(ds[1] - ds[0])
        row['auc_diff_prott5_minus_comp'] = row['auc_prott5'] - row['auc_comp']
        row['diff_lo'], row['diff_hi'] = np.percentile(diffs, [2.5, 97.5])
        thr = np.quantile(S['prott5'][~y_reg, j], 0.99)
        flagged = use & (sc['prott5'] >= thr)
        a, b = int((flagged & pos).sum()), int((flagged & ~pos).sum())
        c, d = int((use & ~flagged & pos).sum()), int((use & ~flagged & ~pos).sum())
        row.update({'flagged_proteins': a + b, 'flagged_atlas_share': a / max(a + b, 1), 'unflagged_atlas_share': c / max(c + d, 1),
                    'odds_ratio': fisher_exact([[a, b], [c, d]])[0], 'fisher_p': fisher_exact([[a, b], [c, d]])[1]})
        rows.append(row)
        print(t['name'], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ('id', 'name')}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(PLM, 'hpa_check.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hpa', required=True)
    run(ap.parse_args().hpa)
