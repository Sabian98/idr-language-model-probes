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
    mo = pd.read_csv(os.path.join(RES, 'plm', 'summary_motifs.csv')).iloc[0]
    rows.append(('hand', 'Known motifs and repeats', mo.gain_auc, mo.gain_auc_lo, mo.gain_auc_hi, mo.gain_auc_scrambled_copy))
    for suffix, lab, grp in (('', 'ESM-2 8M', 'esm'), ('_35M', 'ESM-2 35M', 'esm'), ('_150M', 'ESM-2 150M', 'esm'), ('_650M', 'ESM-2 650M', 'esm'), ('_prott5', 'ProtT5-XL', 'prot')):
        d = json.load(open(os.path.join(RES, 'plm', f'summary_plm{suffix}.json')))
        g, n = d['plm_last_gain'], d['plm_last_net_gain']
        rows.append((grp, lab, g['mean'], g['mean_ci'][0], g['mean_ci'][1], g['mean'] - n['mean']))
    return rows


def draw_design(ax):
    """Panel a. One region goes through three feature routes into a linear probe per Gene Ontology term (coordinates in inches)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 3.64)
    ax.set_ylim(0, 2.82)
    ax.set_aspect('equal')
    ax.axis('off')
    cls = {'K': MD, 'R': MD, 'D': ST, 'E': ST, 'S': DEC, 'T': DEC, 'N': DEC, 'Q': DEC, 'H': DEC, 'C': DEC, 'I': FIX, 'L': FIX, 'M': FIX, 'V': FIX,
           'F': '#EBD58E', 'W': '#EBD58E', 'Y': '#EBD58E'}
    plain = '#E6EFF6'                      # A, P and G
    seq = 'KRALPNNTSSSPQPKKKPLD'
    x0, y0, s = 0.30, 2.52, 0.108
    for i, a in enumerate(seq):
        ax.add_patch(FancyBboxPatch((x0 + i * s, y0), s * 0.9, s * 0.9, boxstyle='round,pad=0,rounding_size=0.02', fc=cls.get(a, plain), ec='white', lw=0.4))
        ax.text(x0 + i * s + s * 0.45, y0 + s * 0.45, a, ha='center', va='center', fontsize=4.6, color=INK)
    ax.text(x0, y0 + 0.17, 'Human IDR region', fontsize=6.4, fontweight='bold', color=INK, va='bottom')
    ax.text(x0 + 1.18, y0 + 0.17, '20,718 regions, 379 Gene Ontology terms', fontsize=5.3, color=INK2, va='bottom')

    def card(y, h, ec, title, sub, tx):
        ax.add_patch(FancyBboxPatch((0.30, y), 2.25, h, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=ec, lw=1.2))
        ax.text(tx, y + h * 0.64, title, fontsize=6.2, fontweight='bold', color=INK, va='center')
        ax.text(tx, y + h * 0.27, sub, fontsize=5.3, color=INK2, va='center', linespacing=1.2)

    c1, c2, c3 = (1.78, 0.52), (1.10, 0.52), (0.28, 0.64)
    card(c1[0], c1[1], MD_L, 'Composition', '20 residue fractions\nand log length', 1.28)
    card(c2[0], c2[1], DEC_L, 'Hand-built order', 'patterning, dipeptides,\nruns, periodicity', 1.28)
    card(c3[0], c3[1], FIX_L, 'Language model', 'ESM-2 (four sizes)\nand ProtT5-XL', 1.28)
    # icon 1, the twenty residue fractions of the example sequence
    aa = 'ACDEFGHIKLMNPQRSTVWY'
    frac = np.array([seq.count(a) for a in aa], float) / len(seq)
    for i, (a, f) in enumerate(zip(aa, frac)):
        ax.add_patch(plt.Rectangle((0.40 + i * 0.039, c1[0] + 0.09), 0.031, max(f / frac.max() * 0.30, 0.012), fc=cls.get(a, plain), ec=MD_L, lw=0.3))
    # icon 2, a pattern score matrix
    cm = LinearSegmentedColormap.from_list('div', [MD, '#F7FAFC', ST])
    rng = np.random.default_rng(4)
    M = rng.normal(size=(6, 6))
    M = (M + M.T) / 2
    for i in range(6):
        for j in range(6):
            ax.add_patch(plt.Rectangle((0.42 + j * 0.073, c2[0] + 0.05 + (5 - i) * 0.073), 0.07, 0.07, fc=cm(0.5 + M[i, j] / 4), ec='white', lw=0.3))
    # icon 3, an embedding of the real sequence and of a scrambled copy
    cg = LinearSegmentedColormap.from_list('emb', ['#F2F9F8', FIX, FIX_L])
    for k, (label, seedv) in enumerate((('real', 1), ('scrambled', 2))):
        v = np.random.default_rng(seedv).random(10)
        for i, val in enumerate(v):
            ax.add_patch(plt.Rectangle((0.40 + i * 0.034, c3[0] + 0.39 - k * 0.24), 0.032, 0.16, fc=cg(val), ec='white', lw=0.3))
        ax.text(0.40 + 10 * 0.034 + 0.04, c3[0] + 0.47 - k * 0.24, label, fontsize=4.8, color=INK2, va='center')
    # the probe
    px, py, pw, ph = 2.83, 0.90, 0.76, 0.86
    ax.add_patch(FancyBboxPatch((px, py), pw, ph, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=ST_L, lw=1.2))
    ax.text(px + pw / 2, py + ph - 0.12, 'Linear probe', fontsize=6.2, fontweight='bold', color=INK, ha='center', va='center')
    ix, iy, isz = px + 0.20, py + 0.28, 0.36
    ax.plot([ix, ix, ix + isz], [iy + isz, iy, iy], color=INK2, lw=0.6)
    ax.plot([ix, ix + isz], [iy, iy + isz], color=REF, lw=0.7, ls=(0, (2, 2)))
    xs = np.array([0, 0.04, 0.12, 0.28, 0.55, 1.0])
    ys = np.array([0, 0.35, 0.58, 0.76, 0.90, 1.0])
    ax.plot(ix + xs * isz, iy + ys * isz, color=ST_L, lw=1.1)
    ax.text(px + pw / 2, py + 0.10, 'one per term,\ngrouped folds', fontsize=5.0, color=INK2, ha='center', va='center', linespacing=1.15)
    # flow
    for y in (c1[0] + c1[1] / 2, c2[0] + c2[1] / 2, c3[0] + c3[1] / 2):
        ax.plot([0.10, 0.28], [y, y], color=MD_L, lw=0.9)
    ax.plot([0.10, 0.10], [c3[0] + c3[1] / 2, y0 + 0.049], color=MD_L, lw=0.9)
    ax.plot([0.10, x0 - 0.02], [y0 + 0.049, y0 + 0.049], color=MD_L, lw=0.9)
    for y in (c1[0] + c1[1] / 2, c2[0] + c2[1] / 2, c3[0] + c3[1] / 2):
        ax.annotate('', xy=(0.30, y), xytext=(0.18, y), arrowprops=dict(arrowstyle='-|>', color=MD_L, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
    for (ya, yb) in ((c1[0] + c1[1] / 2, py + ph - 0.22), (c2[0] + c2[1] / 2, py + ph / 2), (c3[0] + c3[1] / 2, py + 0.22)):
        ax.annotate('', xy=(px, yb), xytext=(2.55, ya), arrowprops=dict(arrowstyle='-|>', color=MD_L, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(1.82, 0.12, 'Output, gain in out-of-fold AUC over composition alone', fontsize=5.6, color=INK, ha='center', va='center')


def fig_overview():
    fig = plt.figure(figsize=(W, 3.15))
    # panel a, design
    axa = fig.add_axes([0.0, 0.03, 0.47, 0.92])
    draw_design(axa)
    letter(axa, 'a', dx=0.0, dy=0.99)
    # panel b, gains
    axb = fig.add_axes([0.655, 0.17, 0.190, 0.73])
    rows = gains()
    y = np.array([12, 11, 10, 9, 8, 7, 6, 4.2, 3.2, 2.2, 1.2, 0.2])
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
    axb.set_xlabel('Gain in AUC')
    axb.grid(axis='x', color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.tick_params(axis='y', length=0)
    axb.spines['left'].set_visible(False)
    axb.plot([], [], 'o', ms=4.6, mfc=MD, mec=MD_L, mew=0.9, label='Real sequence, 95 percent interval')
    axb.plot([], [], 'D', ms=3.6, mfc='white', mec=MD_L, mew=0.9, label='Scrambled copy')
    axb.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2, fontsize=5.8)
    axb.legend(loc='lower right', bbox_to_anchor=(1.55, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2, fontsize=5.8)
    letter(axb, 'b', dx=-1.30, dy=1.07)
    # panel c, the same gains for AUPR
    axc = fig.add_axes([0.875, 0.17, 0.115, 0.73], sharey=axb)
    ap = pd.read_csv(os.path.join(RES, 'plm', 'summary_aupr.csv')).set_index('feature_set')
    mo = pd.read_csv(os.path.join(RES, 'plm', 'summary_motifs.csv')).iloc[0]
    ap.loc['motif'] = {'gain_ci_lo': mo.gain_aupr_lo, 'gain_ci_hi': mo.gain_aupr_hi, 'gain_over_composition': mo.gain_aupr}
    keys = ['nard', 'dip8', 'dip20', 'patch', 'period', 'allord', 'motif', 'esm2_8M', 'esm2_35M', 'esm2_150M', 'esm2_650M', 'prott5']
    axc.axvline(0, color=REF, lw=1.0, zorder=0)
    for yi, (grp, lab, *_), k in zip(y, rows, keys):
        f, e = col[grp]
        r = ap.loc[k]
        axc.plot([r.gain_ci_lo, r.gain_ci_hi], [yi, yi], color=e, lw=1.3, solid_capstyle='round', zorder=2)
        axc.plot(r.gain_over_composition, yi, 'o', ms=4.6, mfc=f, mec=e, mew=0.9, zorder=3)
    axc.set_xlim(-0.01, 0.065)
    axc.set_xticks([0, 0.03, 0.06])
    axc.set_xlabel('Gain in AUPR')
    axc.grid(axis='x', color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    axc.tick_params(axis='y', length=0, labelleft=False)
    axc.spines['left'].set_visible(False)
    letter(axc, 'c', dx=-0.22, dy=1.07)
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
    fig = plt.figure(figsize=(W, 3.4))
    dom = {'Molecular function': (MD, MD_L), 'Cellular component': (FIX, FIX_L)}
    # a, composition against embedding for every term
    axa = fig.add_axes([0.07, 0.44, 0.27, 0.50])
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
    axa.legend(loc='lower right', bbox_to_anchor=(0.98, 0.13), fontsize=6.0, handletextpad=0.2, borderaxespad=0.0)   # the empty triangle below the diagonal
    letter(axa, 'a', dx=-0.24, dy=1.03)
    # b, the gain of every term for the five models
    axb = fig.add_axes([0.07, 0.09, 0.27, 0.20])
    mods = (('8M', '', FIX, FIX_L), ('35M', '_35M', FIX, FIX_L), ('150M', '_150M', FIX, FIX_L), ('650M', '_650M', FIX, FIX_L), ('ProtT5', '_prott5', ST, ST_L))
    axb.axhline(0, color=REF, lw=1.0, zorder=0)
    for k, (nm, sfx, f, e) in enumerate(mods):
        g = pd.read_csv(os.path.join(RES, 'plm', 'auc_plm.csv' if sfx == '' else f'auc_plm{sfx}.csv')).plm_last_gain.to_numpy()
        vp = axb.violinplot(g, positions=[k], widths=0.8, showextrema=False)
        for body in vp['bodies']:
            body.set_facecolor(f)
            body.set_edgecolor(e)
            body.set_linewidth(0.8)
            body.set_alpha(1.0)
        axb.plot(k, np.median(g), 'o', ms=3.4, mfc='white', mec=e, mew=0.9, zorder=3)
    axb.set_xticks(range(len(mods)))
    axb.set_xticklabels([m[0] for m in mods], fontsize=6.0)
    axb.set_ylabel('Gain in AUC')
    axb.grid(axis='y', color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.tick_params(axis='x', length=0)
    letter(axb, 'b', dx=-0.24, dy=1.06)
    # c, the ten largest gains
    axc = fig.add_axes([0.665, 0.09, 0.325, 0.85])
    top = nonredundant_top(a, Y)
    y = np.arange(len(top))[::-1]
    axc.axvline(0.5, color=REF, lw=1.0, zorder=0)
    for yi, jj in zip(y, top):
        r = a.loc[jj]
        f, e = dom[r.domain]
        axc.plot([r.auc_comp, r.auc_plm_last], [yi, yi], color=e, lw=1.3, zorder=2)
        axc.plot(r.auc_comp, yi, 'o', ms=4.4, mfc='white', mec=e, mew=0.9, zorder=3)
        axc.plot(r.auc_plm_last, yi, 'o', ms=4.6, mfc=f, mec=e, mew=0.9, zorder=3)
    axc.set_yticks(y)
    axc.set_yticklabels([f'{a.loc[jj, "name"][0].upper() + a.loc[jj, "name"][1:]} ({int(a.loc[jj, "n_regions"]):,})' for jj in top], fontsize=6.0)
    axc.set_xlim(0.42, 0.95)
    axc.set_xlabel('AUC')
    axc.plot([], [], 'o', ms=4.4, mfc='white', mec=MD_L, mew=0.9, label='Composition alone')
    axc.plot([], [], 'o', ms=4.6, mfc=MD, mec=MD_L, mew=0.9, label='With embedding')
    axc.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2, fontsize=6.0)
    axc.grid(axis='x', color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    axc.tick_params(axis='y', length=0)
    axc.spines['left'].set_visible(False)
    letter(axc, 'c', dx=-0.98, dy=1.02)
    save(fig, 'fig_terms')


def fig_example(size='8M'):
    z = np.load(os.path.join(RES, 'plm', f'attribution_example_{size}.npz'))
    seq, shuf, inside = str(z['seq']), str(z['shuf']), z['inside']
    a, b = int(z['a']), int(z['b'])
    L = len(seq)
    fig = plt.figure(figsize=(W, 2.7))
    ax0 = fig.add_axes([0.075, 0.585, 0.585, 0.30])
    ax1 = fig.add_axes([0.075, 0.14, 0.585, 0.30], sharex=ax0, sharey=ax0)
    ymax = max(np.abs(z['c_orig']).max(), np.abs(z['c_shuf']).max()) * 1.35
    ymin = min(0.0, z['c_orig'].min(), z['c_shuf'].min()) * 1.2
    x = np.arange(1, L + 1)
    for ax, c, s, lg, ttl, ch in ((ax0, z['c_orig'], seq, float(z['logit_orig']), 'Annotated sequence', 'a'),
                                  (ax1, z['c_shuf'], shuf, float(z['logit_shuf']), 'Motif residues shuffled in place', 'b')):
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
        ax.text((a + b + 2) / 2, ymax * 0.97, s[a:b + 1], ha='center', va='top', fontsize=6.0, fontweight='bold', color=INK)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel('Contribution to logit')
        letter(ax, ch, dx=-0.11, dy=1.05)
    ax0.tick_params(labelbottom=False)
    ax1.set_xlabel(f'Residue position (UniProt {str(z["accession"])}, {L} residues)')
    ax1.set_xlim(0, L + 1)
    # c, attribution AUC over all held-out nuclear localization signal regions
    axc = fig.add_axes([0.76, 0.14, 0.225, 0.745])
    bins = np.linspace(0, 1, 21)
    emb, comp = z['all_auc_emb'], z['all_auc_comp']
    axc.axvline(0.5, color=REF, lw=1.0, zorder=0)
    axc.hist(emb, bins=bins, color=FIX, ec=FIX_L, lw=0.5, label=f'Embedding weights, mean {emb.mean():.2f}', zorder=2)
    axc.hist(comp, bins=bins, histtype='step', color=DEC_L, lw=1.5, label=f'Composition weights, mean {comp.mean():.2f}', zorder=3)
    ex = float(z['auc'])
    top = axc.get_ylim()[1] * 1.12
    axc.set_ylim(0, top)
    axc.axvline(ex, ymax=0.93, color=ST_L, lw=1.1, ls=(0, (3, 2)), zorder=4)
    axc.text(ex, top * 0.945, 'Region in a and b', ha='center', va='bottom', fontsize=5.6, color=INK)
    axc.set_xlabel('Attribution AUC of the motif residues')
    axc.set_ylabel(f'Regions (n = {len(emb)})')
    axc.set_xlim(0, 1)
    axc.legend(loc='lower right', bbox_to_anchor=(1.02, 1.0), fontsize=5.6, handlelength=1.0, handletextpad=0.3, borderaxespad=0.2)
    axc.grid(axis='y', color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    letter(axc, 'c', dx=-0.28, dy=1.05)
    save(fig, 'fig_example')


def fig_controls(jcim=False):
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
    if jcim:   # the journal version carries a panel letter because panels are added below the figure; written to the journal folder only
        letter(ax, 'a', dx=-0.065, dy=1.13)
        fig.canvas.draw()
        capitalize(fig)
        fig.savefig(os.path.join(P['project_root'], 'manuscript', 'jcim', 'figs', 'fig_controls.pdf'), facecolor='white', bbox_inches='tight')
        plt.close(fig)
        return
    save(fig, 'fig_controls')


def nonredundant_by(a, Y, col, k, max_jaccard=0.5):
    """Terms ranked by a column, skipping a term that shares more than half of its regions with a better-ranked term already kept."""
    kept = []
    for jj in a.sort_values(col, ascending=False).index:
        yj = Y[:, jj]
        if all((Y[:, q] & yj).sum() / max((Y[:, q] | yj).sum(), 1) < max_jaccard for q in kept):
            kept.append(jj)
        if len(kept) == k:
            break
    return kept


def fig_function():
    """Performance of composition and the ProtT5 embedding per term, in the manner of the protein-level GO prediction analysis of the IDR-ome map."""
    FM = os.path.join(RES, 'plm', 'function_map')
    R = pd.read_csv(os.path.join(FM, 'terms_function_map.csv'))
    roc = np.load(os.path.join(FM, 'roc_selected.npz'))
    fig = plt.figure(figsize=(W, 4.0))
    # a, AUC against precision at a false positive rate of 1 percent
    axa = fig.add_axes([0.07, 0.56, 0.36, 0.38])
    axa.axhline(0.7, color=REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
    axa.axvline(0.35, color=REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
    for nm, f, e, lab in (('comp', MD, MD_L, 'Composition'), ('prott5', ST, ST_L, 'ProtT5-XL embedding')):
        n = int(R[f'reliable_{nm}'].sum())
        ok = R[f'reliable_{nm}']
        axa.scatter(R[f'ppv_{nm}'][~ok], R[f'auc_{nm}'][~ok], s=8, fc=f, ec=e, lw=0.4, alpha=0.55, zorder=2)
        axa.scatter(R[f'ppv_{nm}'][ok], R[f'auc_{nm}'][ok], s=11, fc=f, ec=e, lw=0.6, alpha=1.0, zorder=3, label=f'{lab}, {n} of {len(R)} terms reliable')
    axa.set_xlabel('PPV at the threshold balancing sensitivity and specificity')
    axa.set_ylabel('AUC')
    axa.grid(color=GRID, lw=0.5)
    axa.set_axisbelow(True)
    axa.legend(loc='upper left', bbox_to_anchor=(0.0, 1.22), fontsize=5.8, handletextpad=0.2, borderaxespad=0.0, markerscale=1.0)
    letter(axa, 'a', dx=-0.2, dy=1.17)
    # b, receiver operating characteristic curves of five terms chosen by percentiles of the ProtT5 AUC
    axb = fig.add_axes([0.56, 0.56, 0.20, 0.38])
    terms = [int(x) for x in roc['terms']]
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    ramp = LinearSegmentedColormap.from_list('bg', ['#5E9FDD', '#55B8A4', '#A9D26E'])
    axb.plot([0, 1], [0, 1], color=REF, lw=0.9, zorder=0)
    handles = []
    for k, jj in enumerate(terms):
        c = ramp(k / max(len(terms) - 1, 1))
        ec = tuple(0.75 * v for v in to_rgb(c))
        axb.plot(roc[f'{jj}_comp_fpr'], roc[f'{jj}_comp_tpr'], color=ec, lw=0.9, ls=(0, (2, 1.5)), zorder=2)
        h, = axb.plot(roc[f'{jj}_prott5_fpr'], roc[f'{jj}_prott5_tpr'], color=ec, lw=1.4, zorder=3)
        handles.append((h, f'{R.name.iloc[jj][0].upper() + R.name.iloc[jj][1:]}, {R.auc_prott5.iloc[jj]:.2f}'))
    axb.set_xlabel('False positive rate')
    axb.set_ylabel('True positive rate')
    axb.set_aspect('equal')
    axb.grid(color=GRID, lw=0.5)
    axb.set_axisbelow(True)
    axb.plot([], [], color=INK2, lw=1.4, label='ProtT5-XL embedding')
    axb.plot([], [], color=INK2, lw=0.9, ls=(0, (2, 1.5)), label='Composition')
    axb.legend(loc='lower right', fontsize=5.4, handlelength=1.8, handletextpad=0.3, borderaxespad=0.2)
    leg = fig.legend([h for h, _ in handles], [s for _, s in handles], loc='center left', bbox_to_anchor=(0.775, 0.75), fontsize=5.4, handlelength=1.2, handletextpad=0.4, labelspacing=0.55,
                     title='Term and ProtT5 AUC', title_fontsize=5.6)
    leg._legend_box.align = 'left'
    letter(axb, 'b', dx=-0.34, dy=1.04)
    # c, regions above the threshold at a false positive rate of 1 percent, known when the protein carries the term and new otherwise
    axc = fig.add_axes([0.07, 0.09, 0.90, 0.30])
    rel = R[R.reliable_prott5].copy()
    rel['total'] = rel.known_prott5 + rel.new_prott5
    rel = rel.sort_values('total', ascending=False).reset_index(drop=True)
    x = np.arange(len(rel))
    axc.bar(x, rel.known_prott5, width=0.85, color=MD, edgecolor=MD_L, lw=0.3, label='Known, the protein carries the term', zorder=2)
    axc.bar(x, rel.new_prott5, width=0.85, bottom=rel.known_prott5, color=ST, edgecolor=ST_L, lw=0.3, label='New, the protein does not carry the term', zorder=2)
    axc.set_xlim(-1, len(rel))
    axc.set_xlabel(f'The {len(rel)} terms that are reliable for the ProtT5-XL embedding, ranked by predicted regions')
    axc.set_ylabel('Regions above the threshold')
    axc.grid(axis='y', color=GRID, lw=0.5)
    axc.set_axisbelow(True)
    axc.tick_params(axis='x', length=0, labelbottom=False)
    axc.legend(loc='upper right', fontsize=5.8, handlelength=1.0, borderaxespad=0.2)
    letter(axc, 'c', dx=-0.075, dy=1.04)
    save(fig, 'fig_function')


def fig_signatures(k=24):
    """Composition coefficients of the terms with the best composition AUC, grouped by residue type."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from matplotlib.colors import LinearSegmentedColormap
    FM = os.path.join(RES, 'plm', 'function_map')
    R = pd.read_csv(os.path.join(FM, 'terms_function_map.csv'))
    C = pd.read_csv(os.path.join(FM, 'composition_coefficients.csv'))
    Y = np.load(os.path.join(RES, 'labels.npy')).astype(bool)
    top = nonredundant_by(R, Y, 'auc_comp', k)
    groups = (('Positive', 'KRH'), ('Negative', 'DE'), ('Polar', 'STNQC'), ('Small', 'GAP'), ('Aliphatic', 'ILMV'), ('Aromatic', 'FWY'))
    cols = [a for _, g in groups for a in g]
    M = C.loc[top, cols].to_numpy()
    order = leaves_list(linkage(M, method='average', metric='correlation'))
    M = M[order]
    names = [R.name.iloc[top[i]] for i in order]
    names = [n[0].upper() + n[1:] for n in names]
    ac = R.auc_comp.iloc[[top[i] for i in order]].to_numpy()
    ap = R.auc_prott5.iloc[[top[i] for i in order]].to_numpy()
    fig = plt.figure(figsize=(W, 4.1))
    ax = fig.add_axes([0.40, 0.19, 0.42, 0.70])
    cm = LinearSegmentedColormap.from_list('div', [MD_L, MD, '#F7FAFC', ST, ST_L])
    vmax = np.percentile(np.abs(M), 97)
    im = ax.imshow(M, aspect='auto', cmap=cm, vmin=-vmax, vmax=vmax, interpolation='nearest')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=6.0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=5.6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    pos = 0
    for gname, g in groups:
        ax.text(pos + len(g) / 2 - 0.5, -0.9, gname, ha='center', va='bottom', fontsize=5.6, color=INK)
        pos += len(g)
        if pos < len(cols):
            ax.axvline(pos - 0.5, color='white', lw=1.6)
    cax = fig.add_axes([0.40, 0.085, 0.42, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label('Coefficient of the composition probe, per standard deviation of the residue fraction', fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4, length=2)
    cb.outline.set_visible(False)
    axr = fig.add_axes([0.84, 0.19, 0.14, 0.70], sharey=ax)
    y = np.arange(len(names))
    for yi, a, b in zip(y, ac, ap):
        axr.plot([a, b], [yi, yi], color=ST_L, lw=1.0, zorder=2)
    axr.plot(ac, y, 'o', ms=3.6, mfc='white', mec=MD_L, mew=0.8, zorder=3, label='Composition')
    axr.plot(ap, y, 'o', ms=3.8, mfc=ST, mec=ST_L, mew=0.8, zorder=3, label='ProtT5-XL')
    axr.axvline(0.7, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=0)
    axr.set_xlim(0.55, 0.95)
    axr.set_xlabel('AUC', fontsize=6.4)
    axr.tick_params(axis='y', length=0, labelleft=False)
    axr.tick_params(axis='x', labelsize=5.6)
    axr.grid(axis='x', color=GRID, lw=0.5)
    axr.set_axisbelow(True)
    axr.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=1, fontsize=5.4, handletextpad=0.2, borderaxespad=0.2)
    save(fig, 'fig_signatures')


if __name__ == '__main__':
    fig_overview()
    fig_terms()
    fig_controls()
    if os.path.exists(os.path.join(RES, 'plm', 'function_map', 'composition_coefficients.csv')):
        fig_function()
        fig_signatures()
    fig_regions()
    if os.path.exists(os.path.join(RES, 'plm', 'attribution_example_8M.npz')):
        fig_example()
    print('figures written to', OUT)
