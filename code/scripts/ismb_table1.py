"""
Table 1 of the ISMB paper, built from the result files so that no number is typed by hand.

Columns: median AUC, gain in AUC over composition with its 95 percent cluster-bootstrap interval, gain of the real embedding over the scrambled copy, number of terms with AUC >= 0.7,
median AUPR and gain in AUPR over composition with its interval.

    ~/miniforge3/envs/iclr_arms/bin/python scripts/ismb_table1.py
Writes <results_root>/pilot_composition/table1.csv and table1_rows.tex (the rows of the LaTeX table).
"""
import json
import os

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = yaml.safe_load(open(os.path.join(ROOT, 'configs', 'paths.yaml')))
RES = os.path.join(P['results_root'], 'pilot_composition')
PLM = os.path.join(RES, 'plm')


def f3(x):
    x = 0.0 if abs(x) < 0.0005 else x   # no negative zero
    return f'{x:.3f}'.replace('-', '$-$')


def iv(lo, hi):
    return f'({f3(lo)}, {f3(hi)})'


def main():
    hard = json.load(open(os.path.join(RES, 'summary_hardened.json')))['logit']['median_auc']
    order = json.load(open(os.path.join(RES, 'summary_order.json')))['logit']
    per_order = pd.read_csv(os.path.join(RES, 'auc_order.csv'))
    per_hard = pd.read_csv(os.path.join(RES, 'auc_hardened.csv'))
    ap = pd.read_csv(os.path.join(PLM, 'summary_aupr.csv')).set_index('feature_set')
    mo = pd.read_csv(os.path.join(PLM, 'summary_motifs.csv')).iloc[0]
    ap.loc['motif'] = {'median_aupr': mo.median_aupr, 'gain_over_composition': mo.gain_aupr, 'gain_ci_lo': mo.gain_aupr_lo, 'gain_ci_hi': mo.gain_aupr_hi}
    rows = [('Length only', hard['length'], None, None, int((per_hard.auc_logit_length >= 0.7).sum()), 'length', None),
            ('Composition', order['median_auc']['comp'], None, None, int((per_order.auc_logit_comp >= 0.7).sum()), 'comp', None)]
    for key, lab in (('nard', 'NARDINI-like patterning'), ('dip8', 'Dipeptides, 8 residue types'), ('dip20', 'Dipeptides, 20 amino acids'), ('patch', 'Runs and patches'),
                     ('period', 'Periodicity and entropy'), ('allord', 'All hand-built features')):
        g = order[f'{key}_gain']
        rows.append(('\\quad + ' + lab, order['median_auc'][key], (g['mean'], g['mean_ci'][0], g['mean_ci'][1]), None, int((per_order[f'auc_logit_{key}'] >= 0.7).sum()), key, None))
    rows.append(('\\quad + Known motifs and repeats', mo.median_auc, (mo.gain_auc, mo.gain_auc_lo, mo.gain_auc_hi), None, int(mo['terms_auc_at_least_0.7']), 'motif', None))
    for suffix, lab, ak, pf in (('', 'ESM-2, 8M parameters', 'esm2_8M', 'auc_plm.csv'), ('_35M', 'ESM-2, 35M parameters', 'esm2_35M', 'auc_plm_35M.csv'),
                                ('_150M', 'ESM-2, 150M parameters', 'esm2_150M', 'auc_plm_150M.csv'), ('_650M', 'ESM-2, 650M parameters', 'esm2_650M', 'auc_plm_650M.csv'),
                                ('_prott5', 'ProtT5-XL-UniRef50', 'prott5', 'auc_plm_prott5.csv')):
        d = json.load(open(os.path.join(PLM, f'summary_plm{suffix}.json')))
        g, n = d['plm_last_gain'], d['plm_last_net_gain']
        per = pd.read_csv(os.path.join(PLM, pf))
        rows.append((lab, d['median_auc']['plm_last'], (g['mean'], g['mean_ci'][0], g['mean_ci'][1]), n['mean'], int((per.auc_plm_last >= 0.7).sum()), ak, None))
    out, tex = [], []
    for k, (lab, med, gain, scr, n07, ak, _) in enumerate(rows):
        a = ap.loc[ak]
        has_ap_gain = ak not in ('length', 'comp') or ak == 'length'
        gap = '' if ak == 'comp' else f'{f3(a.gain_over_composition)} {iv(a.gain_ci_lo, a.gain_ci_hi)}'
        cells = [lab, f3(med), '' if gain is None else f'{f3(gain[0])} {iv(gain[1], gain[2])}', '' if scr is None else f3(scr), str(n07), f3(a.median_aupr), gap]
        tex.append(' & '.join(cells) + ' \\\\')
        if k in (8,):
            tex.append('\\midrule')
        out.append({'feature_set': lab.replace('\\quad + ', '+ '), 'median_auc': med, 'gain_auc': None if gain is None else gain[0], 'gain_auc_lo': None if gain is None else gain[1],
                    'gain_auc_hi': None if gain is None else gain[2], 'gain_over_scrambled': scr, 'terms_auc_at_least_0.7': n07, 'median_aupr': a.median_aupr,
                    'gain_aupr': a.gain_over_composition, 'gain_aupr_lo': a.gain_ci_lo, 'gain_aupr_hi': a.gain_ci_hi})
    pd.DataFrame(out).to_csv(os.path.join(RES, 'table1.csv'), index=False)
    open(os.path.join(RES, 'table1_rows.tex'), 'w').write('\n'.join(tex) + '\n')
    print('\n'.join(tex))


if __name__ == '__main__':
    main()
