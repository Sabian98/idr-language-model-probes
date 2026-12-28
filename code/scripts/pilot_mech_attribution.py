"""
mechanism probe 3. Does the language-model probe look at the annotated motif? For a linear probe on composition plus the mean-pooled embedding, the embedding part of the
logit splits exactly into per-residue scores c_i = w . h_i / L, where h_i is the embedding of residue i and w the probe weight (undone for the standardization). Two tests on the
region-level motif labels of UniProt (nuclear localization signal, nuclear export signal, PDZ-binding, SH3-binding), with probes trained on all other folds (folds grouped by mmseqs cluster):
  attribution  within every held-out positive region, the AUC of the per-residue score for residues inside the annotated motif against the residues outside it, averaged over regions.
               Baselines are the composition attribution (the probe's weight on the amino acid fractions, w_aa / L per residue, which highlights residues by identity alone) and chance, 0.5.
  shuffle      the same with the residues of the motif shuffled in place (composition and length unchanged, order lost) against shuffling a random window of the same length
  deletion     the change of the probe logit when the motif residues are removed from the sequence (composition and embedding recomputed), against the change when the same number of
               residues is removed at random positions outside the motif (5 draws per region). If the probe reads the motif, deleting it should lower the logit more.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/pilot_mech_attribution.py [--size 8M] [--limit N]
Writes <results_root>/pilot_composition/plm/summary_mech_attribution_<size>.csv.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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
L_ = load_mod('pilot_idr_labels')
PL = load_mod('pilot_plm')
LABELS = ('nuclear localization signal', 'nuclear export signal', 'pdz-binding', 'sh3-binding')
AA = P.AA


class Embedder:
    def __init__(self, path):
        from transformers import AutoTokenizer, EsmModel
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = EsmModel.from_pretrained(path, local_files_only=True).eval()
        self.dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.model.to(self.dev)

    def residues(self, seqs, bs=16):
        """Per-residue last-layer embeddings, one (L, d) float32 array per sequence."""
        out = [None] * len(seqs)
        order = np.argsort([len(s) for s in seqs])
        for a in range(0, len(order), bs):
            ix = order[a:a + bs]
            enc = self.tok([seqs[i] for i in ix], return_tensors='pt', padding=True)
            enc = {k: v.to(self.dev) for k, v in enc.items()}
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state.cpu().numpy()
            for j, i in enumerate(ix):
                out[i] = h[j, 1:len(seqs[i]) + 1].astype(np.float32)
        return out


def comp_features(seq):
    f = np.array([seq.count(a) for a in AA], float) / len(seq)
    return np.append(f, np.log(len(seq)))


def main(size, limit):
    A, Y, T = P.load()
    reg = pd.read_csv(os.path.join(P.K, 'regions', 'regions.tsv'), sep='\t', usecols=['name', 'start', 'end']).set_index('name').loc[A.name]
    feats = L_.parse_features()
    cl = pd.read_csv(os.path.join(P.OUT, 'protein_clusters.csv')).set_index('accession').cluster
    groups = A.accession.map(cl).to_numpy()
    seqs = A.sequence.tolist()
    comp = np.hstack([P.composition(seqs), P.log_len(A)])
    emb = np.load(os.path.join(P.OUT, 'plm', f'{PL.PREFIX[size]}_real.npz'))['last'].astype(np.float32)
    X = np.hstack([comp, emb])
    folds = list(GroupKFold(5).split(comp, groups=groups))
    fold_of = np.zeros(len(A), int)
    for f, (_, te) in enumerate(folds):
        fold_of[te] = f
    emb_model = Embedder(PL.MODELS[size])
    rng = np.random.default_rng(3)
    rows = []
    for lab in LABELS:
        # annotated intervals of this motif class inside each region, 0-based and inclusive
        iv = {}
        for i, (acc, s0, e0) in enumerate(zip(A.accession, reg.start, reg.end)):
            for ty, f0, f1, note in feats.get(acc, ()):
                if ty == 'MOTIF' and L_.norm_motif(note) == lab and L_.overlap(s0, e0, f0, f1) >= 0.8 * (f1 - f0 + 1):
                    iv.setdefault(i, []).append((max(f0, s0) - s0, min(f1, e0) - s0))
        y = np.zeros(len(A), bool)
        y[list(iv)] = True
        tests = sorted(iv)
        if limit:
            tests = tests[:limit]
        auc_e, auc_c, hit, chance, d_motif, d_rand, s_motif, s_rand = [], [], [], [], [], [], [], []
        for f, (tr, te) in enumerate(folds):
            tf = [i for i in tests if fold_of[i] == f]
            if not tf:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr])
            sc, lr = clf[0], clf[1]
            w = (lr.coef_[0] / sc.scale_)
            w_aa, w_emb = w[:20], w[21:]
            res = emb_model.residues([seqs[i] for i in tf])
            for i, h in zip(tf, res):
                L = len(seqs[i])
                inside = np.zeros(L, bool)
                for a, b in iv[i]:
                    inside[a:b + 1] = True
                if inside.all() or not inside.any():
                    continue
                ce = h @ w_emb / L
                aai = np.array([AA.index(c) for c in seqs[i]])
                cc = w_aa[aai] / L
                auc_e.append(roc_auc_score(inside, ce))
                auc_c.append(roc_auc_score(inside, cc))
                hit.append(bool(inside[int(np.argmax(ce))]))
                chance.append(inside.mean())
                # deletion of the longest annotated interval against random deletions of the same length outside the motif
                a, b = max(iv[i], key=lambda t: t[1] - t[0])
                n = b - a + 1
                if L - n < 10:
                    continue
                def logit(seq):
                    hh = emb_model.residues([seq])[0].mean(0)
                    xx = np.hstack([comp_features(seq), hh])[None, :]
                    return float(clf.decision_function(xx)[0])
                base = logit(seqs[i])
                d_motif.append(logit(seqs[i][:a] + seqs[i][b + 1:]) - base)
                free = [s for s in range(0, L - n + 1) if not inside[s:s + n].any()]
                if free:
                    dr = [logit(seqs[i][:s] + seqs[i][s + n:]) - base for s in rng.choice(free, min(5, len(free)), replace=False)]
                    d_rand.append(float(np.mean(dr)))
                else:
                    d_rand.append(np.nan)
                # shuffling the residues of the motif keeps composition and length exactly, so any drop reflects order, against shuffling a random window of the same length
                def shuffled(seq, s, n_):
                    w = list(seq[s:s + n_])
                    rng.shuffle(w)
                    return seq[:s] + ''.join(w) + seq[s + n_:]
                if n >= 3:
                    s_motif.append(float(np.mean([logit(shuffled(seqs[i], a, n)) - base for _ in range(3)])))
                    if free:
                        s_rand.append(float(np.mean([logit(shuffled(seqs[i], int(rng.choice(free)), n)) - base for _ in range(3)])))
                    else:
                        s_rand.append(np.nan)
                else:
                    s_motif.append(np.nan)
                    s_rand.append(np.nan)
        dm, dr = np.array(d_motif), np.array(d_rand)
        ok = ~np.isnan(dr)
        sm, sr = np.array(s_motif), np.array(s_rand)
        ok2 = ~(np.isnan(sm) | np.isnan(sr))
        rows.append({'label': lab, 'regions': len(auc_e), 'attribution_auc_embedding': float(np.mean(auc_e)), 'attribution_auc_composition': float(np.mean(auc_c)),
                     'top_residue_in_motif': float(np.mean(hit)), 'chance_top_residue': float(np.mean(chance)),
                     'deletion_regions': int(ok.sum()), 'mean_logit_change_motif': float(dm[ok].mean()), 'mean_logit_change_random': float(dr[ok].mean()),
                     'share_motif_drop_larger': float((dm[ok] < dr[ok]).mean()),
                     'wilcoxon_p': float(stats.wilcoxon(dm[ok], dr[ok]).pvalue) if ok.sum() > 5 else np.nan,
                     'shuffle_regions': int(ok2.sum()), 'mean_logit_change_motif_shuffle': float(sm[ok2].mean()), 'mean_logit_change_random_shuffle': float(sr[ok2].mean()),
                     'share_motif_shuffle_drop_larger': float((sm[ok2] < sr[ok2]).mean()),
                     'shuffle_wilcoxon_p': float(stats.wilcoxon(sm[ok2], sr[ok2]).pvalue) if ok2.sum() > 5 else np.nan})
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(P.OUT, 'plm', f'summary_mech_attribution_{size}.csv'), index=False)
    pd.set_option('display.width', 250)
    print('\nattribution and deletion, ESM-2', size)
    print(R.round(3).T.to_string(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='8M')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    main(a.size, a.limit)
