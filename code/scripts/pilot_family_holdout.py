"""
mechanism probe 2. Is the language-model gain family-level knowledge? Folds are grouped so that no protein family is shared between training and test regions:
regions are joined into one group if their proteins share an mmseqs protein cluster (30 percent identity), their sequences share a region cluster (25 percent identity), or their
proteins share the top-level UniProt protein family (first element of the 'Protein families' field, for example 'Protein kinase superfamily' or 'Krueppel C2H2-type zinc-finger protein family').
The gain over composition is then read overall and by family size (no family or at most 2 human members, 3 to 20, more than 20).

    ~/miniforge3/envs/iclr_arms/bin/python scripts/pilot_family_holdout.py [--size 150M]
Needs external/uniprot_families/human_families.tsv.gz, plm embeddings and mmseqs (env mmseqs). Writes <results_root>/pilot_composition/plm/summary_family_<size>.csv.
"""
import argparse
import importlib.util
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('pilot', os.path.join(HERE, 'pilot_composition_patterning.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
PLM = os.path.join(P.OUT, 'plm')
FAM = os.path.join(P.EXT, 'uniprot_families', 'human_families.tsv.gz')
PREFIX = {'8M': 'esm2_8M', '35M': 'esm2_35M', '150M': 'esm2_150M', '650M': 'esm2_650M', 'prott5': 'prott5_xl'}


def region_clusters(seqs):
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, 'regions.fasta')
        with open(fa, 'w') as f:
            for i, s in enumerate(seqs):
                f.write(f'>{i}\n{s}\n')
        subprocess.run([os.path.expanduser('~/miniforge3/envs/mmseqs/bin/mmseqs'), 'easy-cluster', fa, os.path.join(td, 'clu'), os.path.join(td, 'tmp'), '--min-seq-id', '0.25',
                        '-c', '0.4', '--cov-mode', '0', '-s', '7.5', '--threads', '4', '-v', '1'], check=True)
        rc = pd.read_csv(os.path.join(td, 'clu_cluster.tsv'), sep='\t', header=None, names=['rep', 'member'])
    rep_of = dict(zip(rc.member.astype(int), rc.rep.astype(int)))
    return np.array([rep_of.get(i, i) for i in range(len(seqs))])


def main(size):
    A, Y, T = P.load()
    fam = pd.read_csv(FAM, sep='\t').set_index('Entry')['Protein families']
    top = fam.fillna('').str.split(',').str[0].str.strip()
    top_all = top.copy()
    fam_size = top_all[top_all != ''].map(top_all[top_all != ''].value_counts())
    key = A.accession.map(top).fillna('')
    size_of = A.accession.map(fam_size).fillna(0).to_numpy()
    pc = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    pgroups = A.accession.map(pc).to_numpy()
    rgroups = region_clusters(A.sequence.tolist())
    parent = np.arange(len(A))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in (pgroups, rgroups, key.to_numpy()):
        first = {}
        for i, k in enumerate(g):
            if k == '':
                continue
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    gid = np.array([find(i) for i in range(len(A))])
    sizes = pd.Series(gid).value_counts()
    print('regions %d | groups %d | largest group %.1f%% of regions | regions with a family annotation %.1f%%' % (len(A), len(sizes), 100 * sizes.iloc[0] / len(A), 100 * (key != '').mean()), flush=True)
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)])
    emb = np.load(os.path.join(PLM, f'{PREFIX[size]}_real.npz'))['last'].astype(np.float32)
    folds = list(GroupKFold(5).split(comp, groups=gid))
    rng = np.random.default_rng(7)
    u, inv = np.unique(gid, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(100)]).astype(float)
    oof = os.path.join(PLM, f'family_oof_{size}.npz')
    if os.path.exists(oof):
        S = dict(np.load(oof))
    else:
        S = {nm: P.oof_scores(X, Y, folds, 'logit', C=0.1) for nm, X in (('comp', comp), ('plm', np.hstack([comp, emb])))}
        np.savez_compressed(oof, **S)
    rows = []
    strata = {'all regions': np.ones(len(A), bool), 'no family or at most 2 members': size_of <= 2, 'family of 3 to 20 members': (size_of >= 3) & (size_of <= 20),
              'family of more than 20 members': size_of > 20}
    for sname, mask in strata.items():
        ind = mask.astype(float)[None, :]
        ok = (Y & mask[:, None]).sum(0) >= 25
        if ok.sum() < 20:
            continue
        pt = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], ind)[0] for nm in S}
        bs = {nm: P.weighted_auc(S[nm][:, ok], Y[:, ok], W * ind) for nm in S}
        d, dd = bs['plm'] - bs['comp'], pt['plm'] - pt['comp']
        m = np.nanmean(d, axis=1)   # a draw that leaves a term without positives gives an undefined AUC for that term only
        rows.append({'stratum': sname, 'regions': int(mask.sum()), 'terms': int(ok.sum()), 'mean_gain': float(np.nanmean(dd)), 'ci_lo': float(np.nanpercentile(m, 2.5)),
                     'ci_hi': float(np.nanpercentile(m, 97.5)), 'median_auc_comp': float(np.median(pt['comp'])), 'median_auc_plm': float(np.median(pt['plm']))})
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(f'family holdout, ESM-2 {size}: gain over composition')
    print(R.round(4).to_string(index=False), flush=True)
    R.to_csv(os.path.join(PLM, f'summary_family_{size}.csv'), index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='150M')
    main(ap.parse_args().size)
