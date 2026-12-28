"""
Main figures for the ISMB 2027 paper on protein language models and disordered regions, built only from report files under results/pilot_composition on the NAS.
Arial and upright everywhere, light ALBATROSS/IDRome palette, a capital first letter on every in-panel label (enforced at save time), panel letters lowercase.

  overview  a, design (region, three feature routes, linear probe per Gene Ontology term). b, gain in AUC over composition for every feature set, real and scrambled sequence
  regions   a, gain for nine region-level UniProt labels. b, share of regions in which deleting or shuffling the annotated motif lowers the probe logit more than the same change at a random place

  terms     a, composition AUC against AUC with the ProtT5 embedding for 379 terms. b, ten largest non-redundant gains
  example   per-residue contributions of the probe for one typical nuclear localization signal region, before and after shuffling the motif

Writes <results_root>/figures/ismb27/fig_<name>.{png,pdf} and copies the PDFs to manuscript/ismb27/figs/.

    ~/miniforge3/envs/openmpipi/bin/python scripts/figures_ismb27.py
"""
from __future__ import annotations

import json
import os
import re
import shutil

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

MD, MD_L = '#7DB9E2', '#3F7FB0'          # sky blue
ST, ST_L = '#E7A479', '#C0703C'          # orange
FIX, FIX_L = '#6BB6AC', '#3C8A80'        # teal
DEC, DEC_L = '#ABA3D9', '#6E64B0'        # lavender
REF = '#9CC3DD'                          # reference lines (light sky blue)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e3ebf1'
W = 7.0

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7, 'font.style': 'normal',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial', 'mathtext.bf': 'Arial:bold',
    'mathtext.default': 'regular', 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.linewidth': 0.6,
    'xtick.color': INK2, 'ytick.color': INK, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 7, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'legend.frameon': False, 'legend.fontsize': 6.3, 'pdf.fonttype': 42})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = yaml.safe_load(open(os.path.join(ROOT, 'configs', 'paths.yaml')))
RES = os.path.join(P['results_root'], 'pilot_composition')
OUT = os.path.join(P['results_root'], 'figures', 'ismb27')
PAPER = os.path.join(P['project_root'], 'manuscript', 'ismb27', 'figs')
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER, exist_ok=True)


def letter(ax, ch, dx=-0.16, dy=1.04):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=9, fontweight='bold', color=INK, va='bottom')


def capitalize(fig):
    """Capital first letter on every in-panel text (panel letters, numbers and symbols exempt)."""
    def fix(t):
        s = t.get_text()
        m = re.search(r'[A-Za-z]', s)
        if len(s) <= 1 or not m or not re.fullmatch(r'[\s(\[]*', s[:m.start()]):
            return
        if s[m.start()].islower():
            t.set_text(s[:m.start()] + s[m.start()].upper() + s[m.start() + 1:])
    for ax in fig.axes:
        for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels():
            fix(t)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                fix(t)


def save(fig, name):
    fig.canvas.draw()
    capitalize(fig)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, facecolor='white', bbox_inches='tight')
    shutil.copy(os.path.join(OUT, f'{name}.pdf'), os.path.join(PAPER, f'{name}.pdf'))
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def box(ax, x, y, w, h, title, sub, ec, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.6', fc='white', ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', fontsize=fs - 0.6, color=INK2, linespacing=1.2)


def arrow(ax, p, q, color):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', color=color, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))


def gains():
    """Rows of (group, label, gain, ci_lo, ci_hi, gain of the scrambled copy over composition)."""
    o = json.load(open(os.path.join(RES, 'summary_order.json')))['logit']
    rows = []
    for key, lab in (('nard', 'NARDINI-like patterning'), ('dip8', 'Dipeptides, 8 residue types'), ('dip20', 'Dipeptides, 20 amino acids'),
                     ('patch', 'Runs and patches'), ('period', 'Periodicity and entropy'), ('allord', 'All hand-built features')):
        g, n = o[f'{key}_gain'], o[f'{key}_net_gain']
        rows.append(('hand', lab, g['mean'], g['mean_ci'][0], g['mean_ci'][1], g['mean'] - n['mean']))
    for suffix, lab, grp in (('', 'ESM-2 8M', 'esm'), ('_35M', 'ESM-2 35M', 'esm'), ('_150M', 'ESM-2 150M', 'esm'), ('_650M', 'ESM-2 650M', 'esm'), ('_prott5', 'ProtT5-XL', 'prot')):
        d = json.load(open(os.path.join(RES, 'plm', f'summary_plm{suffix}.json')))
        g, n = d['plm_last_gain'], d['plm_last_net_gain']
        rows.append((grp, lab, g['mean'], g['mean_ci'][0], g['mean_ci'][1], g['mean'] - n['mean']))
    return rows


def fig_overview():
    fig = plt.figure(figsize=(W, 3.15))
    # panel a, design
    axa = fig.add_axes([0.01, 0.06, 0.52, 0.84])
    axa.set_xlim(0, 100)
    axa.set_ylim(0, 100)
    axa.axis('off')
    letter(axa, 'a', dx=0.0, dy=1.0)
    box(axa, 2, 36, 21, 28, 'Human IDR', '20,718 regions\n379 Gene\nOntology terms', MD_L, fs=6.2)
    box(axa, 33, 74, 33, 17, 'Composition', '20 fractions, log length', MD_L, fs=6.2)
    box(axa, 33, 44, 33, 17, 'Hand-built order', 'patterning, dipeptides,\nruns, periodicity', DEC_L, fs=6.2)
    box(axa, 33, 12, 33, 17, 'Language model', 'ESM-2 or ProtT5, real and\nscrambled sequence', FIX_L, fs=6.2)
    box(axa, 76, 36, 22, 28, 'Linear probe', 'one per term,\nfolds grouped by\nprotein cluster', ST_L, fs=6.2)
    for y in (82.5, 52.5, 20.5):
        arrow(axa, (24.5, 50), (31.8, y), MD_L)
        arrow(axa, (67.5, y), (74.8, 50), MD_L)
    axa.text(50, 1, 'Output: gain in out-of-fold AUC over composition alone', ha='center', va='center', fontsize=6.2, color=INK)
    # panel b, gains
    axb = fig.add_axes([0.725, 0.17, 0.265, 0.73])
    rows = gains()
    y = np.array([11, 10, 9, 8, 7, 6, 4.2, 3.2, 2.2, 1.2, 0.2])
    col = {'hand': (DEC, DEC_L), 'esm': (FIX, FIX_L), 'prot': (ST, ST_L)}
    axb.axvline(0, color=REF, lw=1.0, zorder=0)
    for yi, (grp, lab, g, lo, hi, scr) in zip(y, rows):
        f, e = col[grp]
        axb.plot([lo, hi], [yi, yi], color=e, lw=1.3, solid_capstyle='round', zorder=2)
        axb.plot(g, yi, 'o', ms=4.6, mfc=f, mec=e, mew=0.9, zorder=3)
        axb.plot(scr, yi, 'D', ms=3.6, mfc='white', mec=e, mew=0.9, zorder=3)
    axb.set_yticks(y)
    axb.set_yticklabels([r[1] for r in rows], fontsize=6.4)
    axb.set_xlim(-0.04, 0.09)
    axb.set_xlabel('Gain in AUC over composition')
    axb.grid(axis='x', color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.tick_params(axis='y', length=0)
    axb.spines['left'].set_visible(False)
    axb.plot([], [], 'o', ms=4.6, mfc=MD, mec=MD_L, mew=0.9, label='Real sequence, 95 percent interval')
    axb.plot([], [], 'D', ms=3.6, mfc='white', mec=MD_L, mew=0.9, label='Scrambled copy')
    axb.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2, fontsize=5.8)
    letter(axb, 'b', dx=-0.95, dy=1.07)
    save(fig, 'fig_overview')


def fig_regions():
    fig = plt.figure(figsize=(W, 2.9))
    axa = fig.add_axes([0.255, 0.17, 0.25, 0.72])
    per = pd.read_csv(os.path.join(RES, 'idr_labels', 'per_label_8M.csv'))
    names = {'motif: pdz-binding': 'PDZ-binding motif', 'ptm: acetyl-lysine': 'Acetyl-lysine', 'motif: nuclear localization signal': 'Nuclear localization signal',
             'ptm: ubiquitin or SUMO cross-link': 'Ubiquitin or SUMO cross-link', 'ptm: at least 3 phosphosites': 'At least three phosphosites',
             'ptm: methyl-arginine': 'Methyl-arginine', 'region: interaction or required-for': 'Interaction or required-for region',
             'motif: nuclear export signal': 'Nuclear export signal', 'motif: sh3-binding': 'SH3-binding motif'}
    kind = {'motif': ('o', 4.8), 'ptm': ('s', 4.0), 'region': ('^', 4.8)}
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    ramp = LinearSegmentedColormap.from_list('bluegreen', ['#5E9FDD', '#58B0D0', '#55B8A4', '#76C47E', '#A9D26E'])
    per = per.sort_values('gain', ascending=False).reset_index(drop=True)
    y = np.arange(len(per))[::-1]
    axa.axvline(0, color=REF, lw=1.0, zorder=0)
    for yi, r in zip(y, per.itertuples()):
        mk, ms = kind[r.label.split(':')[0]]
        fc = ramp(1 - yi / (len(per) - 1))
        ec = tuple(0.72 * c for c in to_rgb(fc))
        axa.plot([r.gain_ci_lo, r.gain_ci_hi], [yi, yi], color=ec, lw=1.3, solid_capstyle='round', zorder=2)
        axa.plot(r.gain, yi, mk, ms=ms + 0.6, mfc=fc, mec=ec, mew=0.9, zorder=3)
    axa.set_yticks(y)
    axa.set_yticklabels([f'{names[l]} ({n:,})' for l, n in zip(per.label, per.regions)], fontsize=6.4)
    axa.set_xlim(-0.14, 0.17)
    axa.set_xlabel('Gain in AUC over composition')
    axa.grid(axis='x', color=GRID, lw=0.5)
    axa.set_axisbelow(True)
    axa.tick_params(axis='y', length=0)
    axa.spines['left'].set_visible(False)
    for lab, (mk, ms) in (('Short motif', kind['motif']), ('Modification site', kind['ptm']), ('Interaction region', kind['region'])):
        axa.plot([], [], mk, ms=ms, mfc='white', mec=INK2, mew=0.9, label=lab)
    axa.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2, fontsize=5.8)
    letter(axa, 'a', dx=-1.05, dy=1.07)
    # panel b, motif tests
    axb = fig.add_axes([0.665, 0.2, 0.325, 0.69])
    m = pd.read_csv(os.path.join(RES, 'plm', 'summary_mech_attribution_8M.csv')).set_index('label')
    order = [('nuclear localization signal', 'Nuclear\nlocalization\nsignal'), ('nuclear export signal', 'Nuclear\nexport\nsignal'),
             ('pdz-binding', 'PDZ-\nbinding\nmotif'), ('sh3-binding', 'SH3-\nbinding\nmotif')]
    x = np.arange(len(order))
    bw = 0.36
    axb.axhline(50, color=REF, lw=1.0, zorder=0)
    for j, (key, lab) in enumerate(order):
        r = m.loc[key]
        for off, share, n, f, e, tag in ((-bw / 2, r.share_motif_drop_larger, r.deletion_regions, MD, MD_L, 'del'), (bw / 2, r.share_motif_shuffle_drop_larger, r.shuffle_regions, FIX, FIX_L, 'shuf')):
            k = round(share * n)
            lo, hi = wilson(k, n)
            axb.bar(j + off, share * 100, width=bw * 0.92, color=f, edgecolor=e, lw=0.9, zorder=2)
            axb.plot([j + off, j + off], [lo * 100, hi * 100], color=e, lw=1.1, zorder=3)
        p = r.shuffle_wilcoxon_p
        axb.text(j + bw / 2, 101.5, 'P < 0.001' if p < 0.001 else f'P = {p:.3f}'.rstrip('0') if p < 0.1 else f'P = {p:.2f}', ha='center', va='bottom', fontsize=5.6, color=INK2)
    axb.set_xticks(x)
    axb.set_xticklabels([o[1] for o in order], fontsize=6.0)
    axb.set_ylim(0, 112)
    axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_ylabel('Regions with a larger drop (percent)')
    axb.tick_params(axis='x', length=0)
    from matplotlib.patches import Patch
    axb.legend(handles=[Patch(fc=MD, ec=MD_L, lw=0.9, label='Delete the motif'), Patch(fc=FIX, ec=FIX_L, lw=0.9, label='Shuffle the motif')],
               loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    letter(axb, 'b', dx=-0.2, dy=1.07)
    save(fig, 'fig_regions')


def nonredundant_top(a, Y, k=10, max_jaccard=0.5):
    """Largest-gain terms, skipping a term that shares more than half of its regions (Jaccard) with a larger-gain term already kept."""
    kept = []
    for j in a.sort_values('plm_last_gain', ascending=False).index:
        yj = Y[:, j]
        if all((Y[:, q] & yj).sum() / max((Y[:, q] | yj).sum(), 1) < max_jaccard for q in kept):
            kept.append(j)
        if len(kept) == k:
            break
    return kept


def fig_terms(model='prott5', label='ProtT5-XL'):
    a = pd.read_csv(os.path.join(RES, 'plm', f'auc_plm_{model}.csv'))
    Y = np.load(os.path.join(RES, 'labels.npy')).astype(bool)
    assert Y.shape[1] == len(a), (Y.shape, len(a))
    fig = plt.figure(figsize=(W, 3.0))
    axa = fig.add_axes([0.06, 0.15, 0.29, 0.72])
    dom = {'Molecular function': (MD, MD_L), 'Cellular component': (FIX, FIX_L)}
    lim = (0.42, 0.95)
    axa.plot(lim, lim, color=REF, lw=1.0, zorder=0)
    for d, (f, e) in dom.items():
        s = a[a.domain == d]
        axa.scatter(s.auc_comp, s.auc_plm_last, s=9, fc=f, ec=e, lw=0.5, alpha=0.85, label=d, zorder=2)
    axa.set_xlim(lim)
    axa.set_ylim(lim)
    axa.set_aspect('equal')
    axa.set_xlabel('AUC of composition')
    axa.set_ylabel(f'AUC with {label} embedding')
    axa.grid(color=GRID, lw=0.5)
    axa.set_axisbelow(True)
    n_above = int((a.auc_plm_last > a.auc_comp).sum())
    axa.text(0.97, 0.05, f'{n_above} of {len(a)} terms above the diagonal', transform=axa.transAxes, ha='right', va='bottom', fontsize=6.0, color=INK2)
    axa.legend(loc='upper left', fontsize=6.0, handletextpad=0.2, borderaxespad=0.2)
    letter(axa, 'a', dx=-0.2, dy=1.03)
    axb = fig.add_axes([0.665, 0.15, 0.325, 0.72])
    top = nonredundant_top(a, Y)
    y = np.arange(len(top))[::-1]
    axb.axvline(0.5, color=REF, lw=1.0, zorder=0)
    for yi, j in zip(y, top):
        r = a.loc[j]
        f, e = dom[r.domain]
        axb.plot([r.auc_comp, r.auc_plm_last], [yi, yi], color=e, lw=1.3, zorder=2)
        axb.plot(r.auc_comp, yi, 'o', ms=4.4, mfc='white', mec=e, mew=0.9, zorder=3)
        axb.plot(r.auc_plm_last, yi, 'o', ms=4.6, mfc=f, mec=e, mew=0.9, zorder=3)
    axb.set_yticks(y)
    axb.set_yticklabels([f'{a.loc[j, "name"][0].upper() + a.loc[j, "name"][1:]} ({int(a.loc[j, "n_regions"]):,})' for j in top], fontsize=6.0)
    axb.set_xlim(0.42, 0.95)
    axb.set_xlabel('AUC')
    axb.plot([], [], 'o', ms=4.4, mfc='white', mec=MD_L, mew=0.9, label='Composition alone')
    axb.plot([], [], 'o', ms=4.6, mfc=MD, mec=MD_L, mew=0.9, label='With embedding')
    axb.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2, fontsize=6.0)
    axb.grid(axis='x', color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.tick_params(axis='y', length=0)
    axb.spines['left'].set_visible(False)
    letter(axb, 'b', dx=-0.98, dy=1.03)
    save(fig, 'fig_terms')


def fig_example(size='8M'):
    z = np.load(os.path.join(RES, 'plm', f'attribution_example_{size}.npz'))
    seq, shuf, inside = str(z['seq']), str(z['shuf']), z['inside']
    a, b = int(z['a']), int(z['b'])
    L = len(seq)
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.14, hspace=0.38)
    ymax = max(np.abs(z['c_orig']).max(), np.abs(z['c_shuf']).max()) * 1.35
    ymin = min(0.0, z['c_orig'].min(), z['c_shuf'].min()) * 1.2
    x = np.arange(1, L + 1)
    for ax, c, s, lg, ttl, ch in ((axes[0], z['c_orig'], seq, float(z['logit_orig']), 'Annotated sequence', 'a'),
                                  (axes[1], z['c_shuf'], shuf, float(z['logit_shuf']), 'Motif residues shuffled in place', 'b')):
        i = 0
        while i < L:                                    # shade the annotated motif
            if inside[i]:
                j = i
                while j + 1 < L and inside[j + 1]:
                    j += 1
                ax.axvspan(i + 0.5, j + 1.5, color=REF, alpha=0.35, lw=0, zorder=0)
                i = j + 1
            else:
                i += 1
        ax.bar(x, c, width=0.85, color=[FIX if v >= 0 else ST for v in c], edgecolor=[FIX_L if v >= 0 else ST_L for v in c], lw=0.4, zorder=2)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_ylim(ymin, ymax)
        ax.set_title(f'{ttl}. Probe logit {lg:.2f}'.replace('-', '\u2212'), fontsize=7)
        ax.text((a + b + 2) / 2, ymax * 0.97, s[a:b + 1], ha='center', va='top', fontsize=6.4, fontweight='bold', color=INK)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel('Contribution to logit')
        letter(ax, ch, dx=-0.075, dy=1.05)
    axes[1].set_xlabel(f'Residue position in the region (UniProt {str(z["accession"])}, {L} residues)')
    axes[1].set_xlim(0, L + 1)
    save(fig, 'fig_example')


def fig_controls():
    """Raw gain, family holdout gain and gain after adjusting for disorder scores and protein context, for the five models."""
    models = (('ESM-2 8M', '', 'summary_family_8M.csv'), ('ESM-2 35M', '_35M', 'summary_family_35M.csv'), ('ESM-2 150M', '_150M', 'summary_family_150M.csv'),
              ('ESM-2 650M', '_650M', 'summary_family_650M.csv'), ('ProtT5-XL', '_prott5', 'summary_family_prott5.csv'))
    rows = []
    for lab, sfx, fam in models:
        d = json.load(open(os.path.join(RES, 'plm', f'summary_plm{sfx}.json')))['plm_last_gain']
        f = pd.read_csv(os.path.join(RES, 'plm', fam)).iloc[0]
        c = pd.read_csv(os.path.join(RES, 'disorder', f'summary_control{sfx}.csv'))
        a = c[(c.stratum == 'all regions') & (c.comparison == 'plm+disorder minus comp+disorder')].iloc[0]
        ctx = c[(c.stratum == 'all regions') & (c.comparison == 'comp+disorder minus comp')].iloc[0].mean_gain
        rows.append((lab, (d['mean'], d['mean_ci'][0], d['mean_ci'][1]), (f.mean_gain, f.ci_lo, f.ci_hi), (a.mean_gain, a.ci_lo, a.ci_hi), ctx))
    fig = plt.figure(figsize=(W, 2.7))
    ax = fig.add_axes([0.075, 0.16, 0.91, 0.62])
    series = (('Raw gain over composition', MD, MD_L, -0.27), ('Family holdout', FIX, FIX_L, 0.0), ('Adjusted for disorder scores and protein context', DEC, DEC_L, 0.27))
    ctx = float(np.mean([r[4] for r in rows]))
    ax.axhline(ctx, color=REF, lw=1.0, zorder=0)
    for k, (lab, raw, fam, adj, _) in enumerate(rows):
        for (nm, f, e, off), v in zip(series, (raw, fam, adj)):
            ax.plot([k + off, k + off], [v[1], v[2]], color=e, lw=1.4, solid_capstyle='round', zorder=2)
            ax.plot(k + off, v[0], 'o', ms=4.8, mfc=f, mec=e, mew=0.9, zorder=3)
            ax.text(k + off, v[2] + 0.002, f'{v[0]:.3f}', ha='center', va='bottom', fontsize=5.4, color=INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 0.098)
    ax.set_ylabel('Gain in AUC over composition')
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', length=0)
    for nm, f, e, off in series:
        ax.plot([], [], 'o', ms=4.8, mfc=f, mec=e, mew=0.9, label=nm)
    ax.plot([], [], color=REF, lw=1.6, label=f'Disorder scores and protein context alone ({ctx:.3f})')
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.2)
    save(fig, 'fig_controls')


if __name__ == '__main__':
    fig_overview()
    fig_terms()
    fig_controls()
    fig_regions()
    if os.path.exists(os.path.join(RES, 'plm', 'attribution_example_8M.npz')):
        fig_example()
    print('figures written to', OUT)
