"""
Data for the GAIVI_PLM_DEEP stage (shallow versus deep probes on frozen language model embeddings of human IDRs).

Writes <stage>/data/probe_data.npz with everything a GPU job needs, so that no result table has to be read on GAIVI:
  names     region names in the order of data/sequences.csv (the order of every embedding file of the Mac pipeline)
  comp      composition features (20 residue fractions and log length), float32, regions x 21
  Y         annotation matrix, uint8, regions x 379 (Gene Ontology terms of molecular function and cellular component)
  fold      outer fold of each region, the same GroupKFold(5) over MMseqs2 protein clusters as the linear probes of pilot_plm.py
  cluster   integer cluster id of each region (used for the inner validation split and the cluster bootstrap)
  terms     GO term names

    ~/miniforge3/envs/iclr_arms/bin/python scripts/plm_deep_stage_data.py
"""
import csv
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(os.path.dirname(HERE), 'gaivi_deep')


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    P = load_mod('pilot_composition_patterning')
    A, Y, T = P.load()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    assert not pd.isna(groups).any(), 'a region has no protein cluster'
    comp = np.hstack([P.composition(A.sequence.tolist()), P.log_len(A)]).astype(np.float32)
    fold = np.full(len(A), -1, np.int8)
    for k, (_, te) in enumerate(GroupKFold(5).split(comp, groups=groups)):
        fold[te] = k
    assert (fold >= 0).all()
    _, cluster = np.unique(groups, return_inverse=True)
    rows = list(csv.DictReader(open(os.path.join(STAGE, 'data', 'sequences.csv'))))
    assert [r['name'] for r in rows] == A.name.tolist(), 'sequences.csv differs from the pilot table'
    assert [r['sequence'] for r in rows] == A.sequence.tolist()
    term_col = 'name' if 'name' in T.columns else T.columns[0]
    out = os.path.join(STAGE, 'data', 'probe_data.npz')
    np.savez_compressed(out, names=A.name.to_numpy().astype(str), comp=comp, Y=Y.astype(np.uint8), fold=fold,
                        cluster=cluster.astype(np.int32), terms=T[term_col].to_numpy().astype(str))
    print('wrote', out)
    print('regions', len(A), 'terms', Y.shape[1], 'clusters', int(cluster.max()) + 1, 'fold sizes', np.bincount(fold).tolist(),
          'positives per term min/median/max', int(Y.sum(0).min()), int(np.median(Y.sum(0))), int(Y.sum(0).max()))


if __name__ == '__main__':
    main()
