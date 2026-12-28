"""
how much of an IDR's Gene Ontology membership is carried by composition, and how much
does patterning add beyond it? Uses the 21,826 human IDRs of the trust-score work (metapredict, 30 to 380 residues) and the
GO terms of trust_function.py (molecular function and cellular component, propagated, at least 200 regions in and out).

Three feature sets, all with log length:
  length       length only
  comp         the 20 amino acid fractions
  comp_pat     composition plus pattern z-scores in the manner of NARDINI (a simplified own implementation, not the NARDINI code):
               for every pair of residue types the asymmetry of local fractions in blobs of 5 and 6 residues, as a z-score against
               scrambled sequences of the same composition and length, plus the sequence charge decoration (SCD) as a z-score
  comp_pat_scr the same pattern z-scores computed on a scrambled copy of every sequence. Composition is kept, order is destroyed,
               so any gain over comp that survives here is a modeling artifact and not order. This is the negative control.
Models are fitted out of fold with folds grouped by protein, so regions of one protein never sit on both sides.

    python -I scripts/pilot_composition_patterning.py --stage labels
    python -I scripts/pilot_composition_patterning.py --stage composition
    python -I scripts/pilot_composition_patterning.py --stage patterning
    python -I scripts/pilot_composition_patterning.py --stage poscontrol  (planted order labels: can the pipeline detect order at all?)
    python -I scripts/pilot_composition_patterning.py --stage order       (order-aware features beyond NARDINI, after hardened)
    python -I scripts/pilot_composition_patterning.py --stage hardened   (needs protein_clusters.csv from mmseqs easy-cluster at 30 percent identity, coverage 0.5)
Writes <results_root>/pilot_composition/.
"""
import argparse
import collections
import os

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = yaml.safe_load(open(os.path.join(ROOT, 'configs', 'paths.yaml')))
K = os.path.join(P['results_root'], 'kdd27')
EXT = os.path.join(P['project_root'], 'external')
OUT = os.path.join(P['results_root'], 'pilot_composition')
MIN_REGIONS = 200
NS = {'molecular_function': 'Molecular function', 'cellular_component': 'Cellular component'}
AA = 'ACDEFGHIKLMNPQRSTVWY'
BLOBS = (5, 6)
N_SCRAMBLES = 100


# ------------------------------------------------------------------------------------------------ the design choice for you
def residue_types():
    """The eight residue types of NARDINI, as written in the methods of Ruff et al. (bioRxiv 10.1101/2025.02.27.640591, v1):
    pol = S, T, N, Q, C, H; hyd = I, L, M, V; pos = K, R; neg = E, D; aro = F, W, Y; ala = A; pro = P; gly = G.
    With k types the pilot measures k * (k + 1) / 2 patterns, the k single types (how clumped each type is) and every pair
    (how segregated or mixed two types are), so 36 patterns for eight types, as in NARDINI.
    """
    return {'polar': 'STNQCH', 'hydrophobic': 'ILMV', 'positive': 'KR', 'negative': 'ED', 'aromatic': 'FWY', 'alanine': 'A',
            'proline': 'P', 'glycine': 'G'}


# ------------------------------------------------------------------------------------------------ Gene Ontology labels
def read_obo(path):
    terms, cur = {}, None
    for line in open(path):
        line = line.strip()
        if line == '[Term]':
            cur = {'parents': [], 'obsolete': False}
        elif line.startswith('[') and line != '[Term]':
            cur = None
        elif cur is not None and line:
            if line.startswith('id: '):
                cur['id'] = line[4:]
                terms[cur['id']] = cur
            elif line.startswith('name: '):
                cur['name'] = line[6:]
            elif line.startswith('namespace: '):
                cur['ns'] = line[11:]
            elif line.startswith('is_obsolete: true'):
                cur['obsolete'] = True
            elif line.startswith('is_a: '):
                cur['parents'].append(line[6:].split(' ')[0])
            elif line.startswith('relationship: part_of '):
                cur['parents'].append(line.split(' ')[2])
    return terms


def ancestors(t, terms, memo):
    if t in memo:
        return memo[t]
    memo[t] = set()
    out = {t}
    for p in terms.get(t, {}).get('parents', []):
        out |= ancestors(p, terms, memo)
    memo[t] = out
    return out


def build_labels():
    os.makedirs(OUT, exist_ok=True)
    terms = read_obo(os.path.join(EXT, 'go', 'go-basic.obo'))
    ann = pd.read_csv(os.path.join(EXT, 'uniprot', 'human_proteome_annotations.tsv.gz'), sep='\t')
    ann = ann[ann['Gene Ontology IDs'].notna()].set_index('Entry')['Gene Ontology IDs']
    f = pd.read_csv(os.path.join(K, 'trust_features', 'features.csv'), usecols=['name', 'accession', 'length'])
    seq = pd.read_csv(os.path.join(K, 'regions', 'regions.tsv'), sep='\t', usecols=['name', 'sequence'])
    f = f.merge(seq, on='name')
    memo, prot_terms = {}, {}
    for acc, ids in ann.items():
        s = set()
        for g in ids.split(';'):
            g = g.strip()
            if g in terms and not terms[g]['obsolete'] and terms[g].get('ns') in NS:
                s |= {a for a in ancestors(g, terms, memo) if terms.get(a, {}).get('ns') in NS and not terms[a]['obsolete']}
        prot_terms[acc] = s
    A = f[f.accession.isin(prot_terms)].reset_index(drop=True)
    cnt = collections.Counter(t for acc in A.accession for t in prot_terms[acc])
    keep = sorted(t for t, n in cnt.items() if n >= MIN_REGIONS and len(A) - n >= MIN_REGIONS)
    Y = np.array([[t in prot_terms[a] for t in keep] for a in A.accession], dtype=bool)
    A.to_csv(os.path.join(OUT, 'regions.csv'), index=False)
    np.save(os.path.join(OUT, 'labels.npy'), Y)
    pd.DataFrame({'id': keep, 'name': [terms[t]['name'] for t in keep], 'domain': [NS[terms[t]['ns']] for t in keep],
                  'n_regions': Y.sum(0), 'n_proteins': [A.accession[Y[:, j]].nunique() for j in range(len(keep))]}
                 ).to_csv(os.path.join(OUT, 'terms.csv'), index=False)
    print('regions', len(A), 'proteins', A.accession.nunique(), 'terms', len(keep))


# ------------------------------------------------------------------------------------------------ features
def composition(seqs):
    X = np.zeros((len(seqs), 20))
    for i, s in enumerate(seqs):
        for j, a in enumerate(AA):
            X[i, j] = s.count(a)
        X[i] /= len(s)
    return X


def pattern_names(types):
    names = list(types)
    return [f'{a}' for a in names] + [f'{a}|{b}' for i, a in enumerate(names) for b in names[i + 1:]] + ['SCD']


def _stats(code, K, g):
    """Pattern statistics for a batch of coded sequences (S, L) with codes 0..K-1 or -1. Returns (S, K + K(K-1)/2)."""
    S, L = code.shape
    oh = np.zeros((S, L, K))
    for k in range(K):
        oh[:, :, k] = code == k
    cs = np.concatenate([np.zeros((S, 1, K)), np.cumsum(oh, axis=1)], axis=1)
    fw = (cs[:, g:, :] - cs[:, :-g, :]) / g                      # (S, L - g + 1, K) local fractions
    fs = oh.mean(1)                                             # (S, K) whole-sequence fractions
    out = [((fw[:, :, a] - fs[:, None, a]) ** 2).mean(1) for a in range(K)]
    for a in range(K):
        for b in range(a + 1, K):
            den = fw[:, :, a] + fw[:, :, b]
            sw = np.where(den > 0, (fw[:, :, a] - fw[:, :, b]) ** 2 / np.where(den > 0, den, 1), 0.0)
            ds = fs[:, a] + fs[:, b]
            s0 = np.where(ds > 0, (fs[:, a] - fs[:, b]) ** 2 / np.where(ds > 0, ds, 1), 0.0)
            out.append(((sw - s0[:, None]) ** 2).mean(1))
    return np.stack(out, axis=1)


def pattern_z(seq, table, K, charge, rng, scramble=False, minf=0.1):
    """z-scores of the pattern statistics of one sequence against scrambles of itself. If scramble, the sequence is first replaced
    by one scramble, which keeps composition and removes order (the negative control). As in NARDINI+, a pattern is set to zero
    when either of its residue types makes up less than minf of the sequence (10 percent in NARDINI+, 0 switches the rule off)."""
    code = table[np.frombuffer(seq.encode(), dtype=np.uint8)]
    q = charge[np.frombuffer(seq.encode(), dtype=np.uint8)]
    if scramble:
        p = rng.permutation(len(code))
        code, q = code[p], q[p]
    L = len(code)
    perm = rng.random((N_SCRAMBLES, L)).argsort(1)
    cs, qs = code[perm], q[perm]
    d = np.arange(L)
    M = np.sqrt(np.abs(d[:, None] - d[None, :]))
    scd = lambda qq: np.einsum('si,ij,sj->s', qq, M, qq) / 2 / L          # noqa: E731
    obs = np.mean([_stats(code[None, :], K, g)[0] for g in BLOBS], axis=0)
    ref = np.mean([_stats(cs, K, g) for g in BLOBS], axis=0)
    z = (obs - ref.mean(0)) / np.where(ref.std(0) > 1e-12, ref.std(0), np.inf)
    fr = np.array([(code == k).mean() for k in range(K)])
    ok = np.array([fr[a] >= minf for a in range(K)] + [fr[a] >= minf and fr[b] >= minf for a in range(K) for b in range(a + 1, K)])
    z = np.where(ok, z, 0.0)
    zs =(scd(q[None, :])[0] - scd(qs).mean()) / (scd(qs).std() if scd(qs).std() > 1e-12 else np.inf)
    return np.append(z, zs)


def pattern_features(seqs, scramble, seed, minf=0.1):
    types = residue_types()
    table = np.full(256, -1)
    for k, res in enumerate(types.values()):
        for a in res:
            table[ord(a)] = k
    charge = np.zeros(256)
    for a in 'KR':
        charge[ord(a)] = 1.0
    for a in 'DE':
        charge[ord(a)] = -1.0
    K_ = len(types)

    def chunk(ix):
        rng = np.random.default_rng(seed + ix[0])
        return np.array([pattern_z(seqs[i], table, K_, charge, rng, scramble, minf) for i in ix])
    parts = np.array_split(np.arange(len(seqs)), 60)
    return np.vstack(Parallel(n_jobs=6)(delayed(chunk)(p) for p in parts)), pattern_names(types)


# ------------------------------------------------------------------------------------------------ models
def cv_auc(X, Y, groups, n_jobs=6):
    folds = list(GroupKFold(5).split(X, groups=groups))

    def one(j):
        y = Y[:, j]
        oof = np.zeros(len(y))
        for tr, te in folds:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            oof[te] = m.fit(X[tr], y[tr]).decision_function(X[te])
        return roc_auc_score(y, oof)
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(j) for j in range(Y.shape[1])))


def log_len(A):
    """Log of the real number of residues. The first pilot runs took np.log of the length column of features.csv, which already is a
    log10 (the file stores log10 of the length), so the covariate was log(log10 L). The hardened stage uses this helper."""
    return np.log(A.sequence.str.len().to_numpy())[:, None]


def load():
    A = pd.read_csv(os.path.join(OUT, 'regions.csv'))
    return A, np.load(os.path.join(OUT, 'labels.npy')), pd.read_csv(os.path.join(OUT, 'terms.csv'))


def stage_composition():
    A, Y, T = load()
    logl = log_len(A)
    comp = composition(A.sequence.tolist())
    T['auc_length'] = cv_auc(logl, Y, A.accession.to_numpy())
    T['auc_comp'] = cv_auc(np.hstack([comp, logl]), Y, A.accession.to_numpy())
    T.to_csv(os.path.join(OUT, 'auc_composition.csv'), index=False)
    print(T[['auc_length', 'auc_comp']].describe().round(3).to_string())
    print('terms where composition beats length by at least 0.05 AUC:', int(((T.auc_comp - T.auc_length) >= 0.05).sum()), 'of', len(T))


def stage_patterning(minf=0.1, tag=''):
    A, Y, T0 = load()
    T = pd.read_csv(os.path.join(OUT, 'auc_composition.csv'))
    logl = log_len(A)
    comp = np.hstack([composition(A.sequence.tolist()), logl])
    seqs = A.sequence.tolist()
    real, names = pattern_features(seqs, False, 1, minf)
    scr, _ = pattern_features(seqs, True, 2, minf)
    pd.DataFrame(real, columns=names).assign(name=A.name).to_csv(os.path.join(OUT, f'pattern_z_real{tag}.csv'), index=False)
    g = A.accession.to_numpy()
    T['auc_comp_pat'] = cv_auc(np.hstack([comp, real]), Y, g)
    T['auc_comp_pat_scr'] = cv_auc(np.hstack([comp, scr]), Y, g)
    T['gain'] = T.auc_comp_pat - T.auc_comp
    T['gain_scr'] = T.auc_comp_pat_scr - T.auc_comp
    T.to_csv(os.path.join(OUT, f'auc_patterning{tag}.csv'), index=False)
    print(T[['auc_length', 'auc_comp', 'auc_comp_pat', 'auc_comp_pat_scr', 'gain', 'gain_scr']].describe().round(3).to_string())
    print(T.sort_values('gain', ascending=False)[['name', 'n_regions', 'auc_comp', 'auc_comp_pat', 'gain', 'gain_scr']].head(12).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------ hardened round
def oof_scores(X, Y, folds, kind, n_jobs=6, C=1.0):
    """Out-of-fold scores (regions x terms) of one model type on one feature set."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    def one(j):
        y = Y[:, j]
        o = np.zeros(len(y), dtype=np.float32)
        for tr, te in folds:
            if kind == 'logit':
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            else:
                m = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0,
                                                   early_stopping=False, random_state=0)
            m.fit(X[tr], y[tr])
            o[te] = m.decision_function(X[te]) if kind == 'logit' else m.predict_proba(X[te])[:, 1]
        return o
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(one)(j) for j in range(Y.shape[1])), axis=1)


def weighted_auc(S, Y, W):
    """AUC of every term for every bootstrap weight vector. S, Y are (regions x terms), W is (draws x regions). Returns (draws x terms)."""
    out = np.zeros((W.shape[0], S.shape[1]))
    for j in range(S.shape[1]):
        o = np.argsort(S[:, j], kind='stable')
        y, w = Y[o, j].astype(float), W[:, o]
        neg_below = np.cumsum(w * (1 - y), axis=1)
        wp, wn = (w * y).sum(1), (w * (1 - y)).sum(1)
        out[:, j] = (w * y * neg_below).sum(1) / (wp * wn)
    return out


def stage_hardened(draws=100):
    import json
    A, Y, T = load()
    cl = pd.read_csv(os.path.join(OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    seqs = A.sequence.tolist()
    comp = np.hstack([composition(seqs), log_len(A)])
    real = pd.read_csv(os.path.join(OUT, 'pattern_z_real.csv')).drop(columns='name')
    sp = os.path.join(OUT, 'pattern_z_scr.csv')
    if os.path.exists(sp):
        scr = pd.read_csv(sp).to_numpy()
    else:
        scr, names = pattern_features(seqs, True, 2, 0.1)
        pd.DataFrame(scr, columns=names).to_csv(sp, index=False)
    sets = {'length': log_len(A), 'comp': comp, 'comp_pat': np.hstack([comp, real.to_numpy()]), 'comp_pat_scr': np.hstack([comp, scr])}
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    summ = {'folds': 'grouped by mmseqs cluster at 30 percent identity (protein level)', 'clusters': int(len(u)), 'draws': draws}
    for kind, names_ in (('logit', list(sets)), ('boost', ['comp', 'comp_pat', 'comp_pat_scr'])):
        bs, pt = {}, {}
        for nm in names_:
            S = oof_scores(sets[nm], Y, folds, kind)
            pt[nm] = weighted_auc(S, Y, np.ones((1, len(Y))))[0]
            bs[nm] = weighted_auc(S, Y, W)
            T[f'auc_{kind}_{nm}'] = pt[nm]
            print(kind, nm, 'median AUC %.3f' % np.median(pt[nm]), flush=True)
        g = {'gain': ('comp_pat', 'comp'), 'net_gain': ('comp_pat', 'comp_pat_scr'), 'scr_gain': ('comp_pat_scr', 'comp')}
        r = {}
        for k, (a, b) in g.items():
            d = bs[a] - bs[b]
            T[f'{kind}_{k}'] = pt[a] - pt[b]
            T[f'{kind}_{k}_lo'] = np.percentile(d, 2.5, axis=0)
            T[f'{kind}_{k}_hi'] = np.percentile(d, 97.5, axis=0)
            r[k] = {'mean': float((pt[a] - pt[b]).mean()), 'median': float(np.median(pt[a] - pt[b])),
                    'mean_ci': [float(np.percentile(d.mean(1), 2.5)), float(np.percentile(d.mean(1), 97.5))],
                    'median_ci': [float(np.percentile(np.median(d, axis=1), 2.5)), float(np.percentile(np.median(d, axis=1), 97.5))],
                    'terms_ci_above_zero': int((np.percentile(d, 2.5, axis=0) > 0).sum()), 'terms': int(d.shape[1])}
        r['median_auc'] = {nm: float(np.median(pt[nm])) for nm in names_}
        summ[kind] = r
    T.to_csv(os.path.join(OUT, 'auc_hardened.csv'), index=False)
    json.dump(summ, open(os.path.join(OUT, 'summary_hardened.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    for kind in ('logit', 'boost'):
        print(kind, 'terms with the largest net gain')
        print(T.sort_values(f'{kind}_net_gain', ascending=False)[['name', 'n_regions', f'auc_{kind}_comp', f'auc_{kind}_comp_pat', f'{kind}_net_gain',
                                                                    f'{kind}_net_gain_lo', f'{kind}_net_gain_hi']].head(10).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------ order-aware features round
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
      'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
AAI = np.full(256, -1)
for _i, _a in enumerate(AA):
    AAI[ord(_a)] = _i
KDA = np.array([KD[a] for a in AA])
FAMILIES = ('nard', 'dip8', 'dip20', 'patch', 'period')


def order_family_features(seq, t8, rng=None):
    """Order-aware features of one sequence that go beyond composition. If rng is given the sequence is scrambled first (negative control).
    dip20  observed minus expected counts of the 400 dipeptides given composition, in units of sqrt(expected + 1)
    dip8   the same for the 64 pairs of the eight NARDINI types
    patch  highest fraction of each residue in a 10-residue window, longest run of each residue, and N-terminal third minus C-terminal
           third for the eight types
    period hydrophobic moment (mean and maximum over 11-residue windows) at 100 and 160 degrees, window entropy (12 residues: mean,
           minimum, share below 2.5 bits), excess identity of residues at lags 1 to 7 over what composition predicts"""
    idx = AAI[np.frombuffer(seq.encode(), np.uint8)]
    if rng is not None:
        idx = rng.permutation(idx)
    L = len(idx)
    f = np.bincount(idx, minlength=20) / L
    out = {}
    c = np.bincount(idx[:-1] * 20 + idx[1:], minlength=400).astype(float)
    e = (L - 1) * np.outer(f, f).ravel()
    out['dip20'] = (c - e) / np.sqrt(e + 1.0)
    t = t8[idx]
    ok = (t[:-1] >= 0) & (t[1:] >= 0)
    c8 = np.bincount(t[:-1][ok] * 8 + t[1:][ok], minlength=64).astype(float)
    f8 = np.bincount(t[t >= 0], minlength=8) / L
    e8 = (L - 1) * np.outer(f8, f8).ravel()
    out['dip8'] = (c8 - e8) / np.sqrt(e8 + 1.0)
    oh = np.zeros((L, 20))
    oh[np.arange(L), idx] = 1
    cs = np.vstack([np.zeros((1, 20)), np.cumsum(oh, 0)])
    w = min(10, L)
    maxwin = ((cs[w:] - cs[:-w]) / w).max(0)
    run = np.zeros(20)
    brk = np.flatnonzero(np.diff(idx) != 0) + 1
    for s_, e_ in zip(np.concatenate([[0], brk]), np.concatenate([brk, [L]])):
        run[idx[s_]] = max(run[idx[s_]], e_ - s_)
    th = max(1, L // 3)
    grad = np.bincount(t[:th][t[:th] >= 0], minlength=8) / th - np.bincount(t[-th:][t[-th:] >= 0], minlength=8) / th
    out['patch'] = np.concatenate([maxwin, run, grad])
    h = KDA[idx]
    w = min(11, L)
    feats = []
    for deg in (100, 160):
        C = np.concatenate([[0], np.cumsum(h * np.exp(1j * np.deg2rad(deg) * np.arange(L)))])
        mu = np.abs(C[w:] - C[:-w]) / w
        feats += [mu.mean(), mu.max()]
    w2 = min(12, L)
    p = (cs[w2:] - cs[:-w2]) / w2
    ent = -(p * np.log2(np.where(p > 0, p, 1.0))).sum(1)
    feats += [ent.mean(), ent.min(), (ent < 2.5).mean()]
    s2 = (f ** 2).sum()
    feats += [((idx[:-k] == idx[k:]).mean() - s2) if L > k else 0.0 for k in range(1, 8)]
    out['period'] = np.array(feats)
    return out


def order_features(seqs, scramble, seed):
    t8 = np.full(20, -1)
    for k, res in enumerate(residue_types().values()):
        for a in res:
            t8[AA.index(a)] = k

    def chunk(ix):
        rng = np.random.default_rng(seed + ix[0]) if scramble else None
        rows = [order_family_features(seqs[i], t8, rng) for i in ix]
        return {fam: np.array([r[fam] for r in rows]) for fam in ('dip20', 'dip8', 'patch', 'period')}
    parts = Parallel(n_jobs=6)(delayed(chunk)(p) for p in np.array_split(np.arange(len(seqs)), 60))
    return {fam: np.vstack([p[fam] for p in parts]) for fam in ('dip20', 'dip8', 'patch', 'period')}


def stage_order(draws=100, boost_min_regions=500):
    import json
    A, Y, T = load()
    cl = pd.read_csv(os.path.join(OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    seqs = A.sequence.tolist()
    comp = np.hstack([composition(seqs), log_len(A)])
    cache = {}
    for scr, seed in ((False, 11), (True, 12)):
        path = os.path.join(OUT, f'order_features_{"scr" if scr else "real"}.npz')
        if os.path.exists(path):
            cache[scr] = dict(np.load(path))
        else:
            cache[scr] = order_features(seqs, scr, seed)
            np.savez_compressed(path, **cache[scr])
    nard = {False: pd.read_csv(os.path.join(OUT, 'pattern_z_real.csv')).drop(columns='name').to_numpy(),
            True: pd.read_csv(os.path.join(OUT, 'pattern_z_scr.csv')).to_numpy()}
    fam = {s: {'nard': nard[s], 'dip8': cache[s]['dip8'], 'dip20': cache[s]['dip20'], 'patch': cache[s]['patch'], 'period': cache[s]['period']}
           for s in (False, True)}
    for s in (False, True):
        fam[s]['allord'] = np.hstack([fam[s][k] for k in ('nard', 'dip8', 'patch', 'period')])
    names = ('nard', 'dip8', 'dip20', 'patch', 'period', 'allord')
    sets = {'comp': comp}
    for s, tag in ((False, ''), (True, '_scr')):
        for k in names:
            sets[k + tag] = np.hstack([comp, fam[s][k]])
    print({k: v.shape[1] for k, v in sets.items()}, flush=True)
    folds = list(GroupKFold(5).split(comp, groups=groups))
    rng = np.random.default_rng(7)
    u, inv = np.unique(groups, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(draws)]).astype(float)
    sub = np.flatnonzero(T.n_regions.to_numpy() >= boost_min_regions)
    summ = {'terms_all': int(Y.shape[1]), 'terms_boost': int(len(sub)), 'draws': draws, 'folds': 'mmseqs clusters at 30 percent identity'}
    res = {}
    for kind, cols, skip in (('logit', np.arange(Y.shape[1]), ()), ('boost', sub, ('dip20', 'dip20_scr'))):
        pt, bs = {}, {}
        for nm, X in sets.items():
            if nm in skip:
                continue
            S = oof_scores(X, Y[:, cols], folds, kind, C=0.1)
            pt[nm] = weighted_auc(S, Y[:, cols], np.ones((1, len(Y))))[0]
            bs[nm] = weighted_auc(S, Y[:, cols], W)
            print(kind, nm, 'median AUC %.4f' % np.median(pt[nm]), flush=True)
            T.loc[cols, f'auc_{kind}_{nm}'] = pt[nm]
        r = {'median_auc': {k: float(np.median(v)) for k, v in pt.items()}}
        for k in names:
            if k not in pt or (k + '_scr') not in pt:
                continue
            g, n_ = bs[k] - bs['comp'], bs[k] - bs[k + '_scr']
            for lab, d, a_, b_ in (('gain', g, k, 'comp'), ('net_gain', n_, k, k + '_scr')):
                dd = pt[a_] - pt[b_]
                T.loc[cols, f'{kind}_{k}_{lab}'] = dd
                T.loc[cols, f'{kind}_{k}_{lab}_lo'] = np.percentile(d, 2.5, axis=0)
                r[f'{k}_{lab}'] = {'mean': float(dd.mean()), 'median': float(np.median(dd)),
                                   'mean_ci': [float(np.percentile(d.mean(1), 2.5)), float(np.percentile(d.mean(1), 97.5))],
                                   'terms_ci_above_zero': int((np.percentile(d, 2.5, axis=0) > 0).sum()), 'terms': int(d.shape[1]),
                                   'terms_gain_above_0.02': int((dd > 0.02).sum())}
        summ[kind] = r
        res[kind] = (pt, bs)
    T.to_csv(os.path.join(OUT, 'auc_order.csv'), index=False)
    json.dump(summ, open(os.path.join(OUT, 'summary_order.json'), 'w'), indent=1)
    for kind in ('logit', 'boost'):
        print('\n', kind)
        for k in names:
            if f'{k}_gain' in summ[kind]:
                g, n_ = summ[kind][f'{k}_gain'], summ[kind][f'{k}_net_gain']
                print('  %-7s gain %+.4f [%+.4f, %+.4f]  net %+.4f [%+.4f, %+.4f]  terms net CI>0: %d of %d' % (
                    k, g['mean'], *g['mean_ci'], n_['mean'], *n_['mean_ci'], n_['terms_ci_above_zero'], n_['terms']), flush=True)


# ------------------------------------------------------------------------------------------------ positive control
def planted_labels(score, target_auc, prevalence, seed):
    """Label = 1 for the top share of (score + noise), with the noise level set by bisection so that the AUC of the score for the label
    equals target_auc."""
    n = len(score)
    eps = np.random.default_rng(seed).standard_normal(n)

    def lab(tau):
        z = score + tau * eps
        return z > np.quantile(z, 1 - prevalence)
    lo, hi = 1e-3, 60.0
    for _ in range(28):
        mid = np.sqrt(lo * hi)
        if roc_auc_score(lab(mid), score) > target_auc:
            lo = mid
        else:
            hi = mid
    return lab(np.sqrt(lo * hi))


def stage_poscontrol(reps=8, doses=(0.55, 0.60, 0.65), prevalence=0.08):
    import json
    import re
    A, Y0, T0 = load()
    cl = pd.read_csv(os.path.join(OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    seqs = A.sequence.tolist()
    comp = np.hstack([composition(seqs), log_len(A)])
    real = dict(np.load(os.path.join(OUT, 'order_features_real.npz')))
    scr = dict(np.load(os.path.join(OUT, 'order_features_scr.npz')))
    nard = {False: pd.read_csv(os.path.join(OUT, 'pattern_z_real.csv')).drop(columns='name').to_numpy(),
            True: pd.read_csv(os.path.join(OUT, 'pattern_z_scr.csv')).to_numpy()}
    D = np.hstack([np.ones((len(comp), 1)), comp])

    def resid(s):
        r = s - D @ np.linalg.lstsq(D, s, rcond=None)[0]
        return (r - r.mean()) / r.std()

    def normal_scores(x):
        from scipy.stats import norm, rankdata
        return norm.ppf((rankdata(x) - 0.5) / len(x))
    tract = np.array([max([len(m.group()) for m in re.finditer(r'(?:SR)+S?|(?:RS)+R?', s)] or [0]) for s in seqs], float)
    f20 = comp[:, :20]
    scores = {'moment': resid(normal_scores(real['period'][:, 1])),            # strongest 100-degree hydrophobic moment, composition removed
              'charge_pattern': resid(normal_scores(-nard[False][:, -1])),       # charge segregation (negative SCD z), composition removed
              'SR_repeat': resid(normal_scores(tract)),                          # longest alternating Ser-Arg tract, composition removed
              'composition': (lambda v: (v - v.mean()) / v.std())(f20[:, AA.index('K')] + f20[:, AA.index('R')] - f20[:, AA.index('D')] - f20[:, AA.index('E')]),
              'null': np.random.default_rng(5).standard_normal(len(comp))}
    cols, meta = [], []
    for ty, sc in scores.items():
        for d in ((0.5,) if ty == 'null' else doses):
            for r in range(reps):
                y = (np.random.default_rng(100 + r).random(len(sc)) < prevalence) if ty == 'null' else planted_labels(sc, d, prevalence, 1000 * r + int(d * 100))
                cols.append(y)
                meta.append({'type': ty, 'dose': d, 'rep': r, 'auc_true_score': float(roc_auc_score(y, sc))})
    Y = np.stack(cols, axis=1)
    M = pd.DataFrame(meta)
    print('planted labels', Y.shape, 'prevalence %.3f' % Y.mean(), flush=True)
    names = ('nard', 'dip8', 'dip20', 'patch', 'period', 'allord')
    fam = {s: {'nard': nard[s], 'dip8': (real if not s else scr)['dip8'], 'dip20': (real if not s else scr)['dip20'],
               'patch': (real if not s else scr)['patch'], 'period': (real if not s else scr)['period']} for s in (False, True)}
    for s in (False, True):
        fam[s]['allord'] = np.hstack([fam[s][k] for k in ('nard', 'dip8', 'patch', 'period')])
    sets = {'comp': comp}
    for s, tag in ((False, ''), (True, '_scr')):
        for k in names:
            sets[k + tag] = np.hstack([comp, fam[s][k]])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    ones = np.ones((1, len(Y)))
    for kind, sel, keep in (('logit', np.arange(Y.shape[1]), list(sets)),
                            ('boost', np.flatnonzero(((M.dose == 0.60) | (M.type == 'null')).to_numpy()), ['comp', 'nard', 'period', 'allord', 'period_scr', 'allord_scr'])):
        for nm in keep:
            S = oof_scores(sets[nm], Y[:, sel], folds, kind, C=0.1)
            M.loc[sel, f'auc_{kind}_{nm}'] = weighted_auc(S, Y[:, sel], ones)[0]
            print(kind, nm, 'done', flush=True)
    M.to_csv(os.path.join(OUT, 'poscontrol_auc.csv'), index=False)
    out = {}
    for kind in ('logit', 'boost'):
        g = M.dropna(subset=[f'auc_{kind}_comp'])
        rows = []
        for (ty, d), x in g.groupby(['type', 'dose']):
            r = {'type': ty, 'dose': d, 'n': len(x), 'auc_true_score': x.auc_true_score.mean(), 'comp_only': x[f'auc_{kind}_comp'].mean()}
            for k in names:
                if f'auc_{kind}_{k}' in x and f'auc_{kind}_{k}_scr' in x:
                    r[f'{k}_gain'] = (x[f'auc_{kind}_{k}'] - x[f'auc_{kind}_comp']).mean()
                    r[f'{k}_gain_sd'] = (x[f'auc_{kind}_{k}'] - x[f'auc_{kind}_comp']).std()
                    r[f'{k}_net'] = (x[f'auc_{kind}_{k}'] - x[f'auc_{kind}_{k}_scr']).mean()
            rows.append(r)
        R = pd.DataFrame(rows)
        out[kind] = R
        pd.set_option('display.width', 250)
        print('\n', kind, '(mean over replicates; gain = comp plus family minus comp, net = minus the scrambled-feature control)')
        print(R.round(4).to_string(index=False), flush=True)
        R.to_csv(os.path.join(OUT, f'summary_poscontrol_{kind}.csv'), index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['labels', 'composition', 'patterning', 'hardened', 'order', 'poscontrol'])
    ap.add_argument('--min-frac', type=float, default=0.1, help='patterns of types rarer than this are set to zero (0 switches it off)')
    ap.add_argument('--tag', default='', help='suffix of the output files, for sensitivity runs')
    a = ap.parse_args()
    if a.stage == 'patterning':
        stage_patterning(a.min_frac, a.tag)
    elif a.stage == 'hardened':
        stage_hardened()
    elif a.stage == 'order':
        stage_order()
    elif a.stage == 'poscontrol':
        stage_poscontrol()
    else:
        {'labels': build_labels, 'composition': stage_composition}[a.stage]()
