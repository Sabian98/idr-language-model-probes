"""
per-residue disorder scores for the folded-versus-disordered control of the composition and language-model analysis.

  meta   metapredict 3 (the predictor that defined the regions), run on the FULL-LENGTH proteins and sliced to each region, plus protein-level
         context (fraction of the protein predicted disordered, protein length)
  aiupred AIUPred (an independent predictor), run on the region sequence alone

For each region the script writes the mean score, the share of residues above 0.5 and above 0.8, the longest run of residues at or below 0.5 (an ordered
island inside the region) and, for metapredict, the protein context.

    ~/miniforge3/envs/metapredict/bin/python scripts/pilot_disorder_scores.py meta <proteome.fasta>
    ~/miniforge3/envs/aiupred/bin/python scripts/pilot_disorder_scores.py aiupred
Writes <results_root>/pilot_composition/disorder/{meta,aiupred}_regions.csv. Needs only numpy and the standard library plus the predictor.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = next(line.split(':', 1)[1].strip() for line in open(os.path.join(ROOT, 'configs', 'paths.yaml')) if line.startswith('results_root:'))  # no yaml in these envs
OUT = os.path.join(RESULTS, 'pilot_composition', 'disorder')
REGIONS = os.path.join(RESULTS, 'kdd27', 'regions', 'regions.tsv')
KEEP = os.path.join(RESULTS, 'pilot_composition', 'regions.csv')


NONSTD = str.maketrans('UOBZJX', 'CKDELG')


def regions():
    keep = {r['name'] for r in csv.DictReader(open(KEEP))}
    rows = []
    with open(REGIONS) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['name'] in keep:
                rows.append(r)
    return rows


def summarize(sc):
    sc = np.asarray(sc, float)
    below = sc <= 0.5
    run = best = 0
    for b in below:
        run = run + 1 if b else 0
        best = max(best, run)
    return {'mean': float(sc.mean()), 'min': float(sc.min()), 'frac_gt05': float((sc > 0.5).mean()), 'frac_gt08': float((sc > 0.8).mean()), 'longest_ordered_run': int(best)}


def run_meta(fasta):
    import metapredict as meta
    seqs, cur = {}, None
    for line in open(fasta):
        if line.startswith('>'):
            cur = line.split('|')[1]
            seqs[cur] = ''
        else:
            seqs[cur] += line.strip()
    rows = regions()
    by_prot = {}
    for r in rows:
        by_prot.setdefault(r['accession'], []).append(r)
    out = []
    for i, (acc, rs) in enumerate(by_prot.items()):
        full = np.asarray(meta.predict_disorder(seqs[acc].translate(NONSTD)), float)   # selenocysteine and other letters mapped for prediction only
        for r in rs:
            s, e = int(r['start']), int(r['end'])
            d = summarize(full[s - 1:e])
            d.update({'name': r['name'], 'protein_length': len(full), 'protein_frac_disordered': float((full > 0.5).mean()), 'n_regions_in_protein': len(rs)})
            out.append(d)
        if i % 1000 == 0:
            print('meta', i, len(by_prot), flush=True)
    return out


def run_aiupred():
    from aiupred import AIUPred
    m = AIUPred()
    out = []
    rows = regions()
    for i, r in enumerate(rows):
        d = summarize(m.predict_disorder(r['sequence']))
        d['name'] = r['name']
        out.append(d)
        if i % 1000 == 0:
            print('aiupred', i, len(rows), flush=True)
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1]
    res = run_meta(sys.argv[2]) if which == 'meta' else run_aiupred()
    with open(os.path.join(OUT, f'{which}_regions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    print('wrote', len(res), 'regions')
