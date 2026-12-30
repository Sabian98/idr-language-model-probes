"""
Assemble the public release of the paper on protein language models and disordered regions in a local folder (nothing is uploaded).

Writes <project_root>/release/idr-language-model-probes/:
  README.md          what each file is, how the numbers of the paper map to tables, how to rerun
  tables/            the result tables behind every number, figure and table of the paper
  results/           inputs in the layout the scripts expect (regions, Gene Ontology labels, protein clusters, disorder summaries)
  external/          the two UniProt annotation files used (CC BY 4.0) with their source notes
  code/              the scripts as used, a config with relative paths, and the GPU embedding job

Embeddings are not shipped (they are rebuilt by code/gaivi/embed.py). Personal paths and names are removed from the copies.

    python scripts/build_ismb_release.py
"""
from __future__ import annotations

import os
import re
import shutil

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = yaml.safe_load(open(os.path.join(ROOT, 'configs', 'paths.yaml')))
R = P['results_root']
PC = os.path.join(R, 'pilot_composition')
OUT = os.path.join(P['project_root'], 'release', 'idr-language-model-probes')
SCRIPTS = ['pilot_composition_patterning.py', 'pilot_plm.py', 'pilot_disorder_scores.py', 'pilot_disorder_control.py', 'pilot_idr_labels.py', 'pilot_family_holdout.py',
           'pilot_mech_attribution.py', 'ismb_attribution_example.py', 'ismb_aupr.py', 'ismb_table1.py', 'ismb_function_map.py', 'ismb_length_cutoff.py', 'ismb_motif_features.py', 'ismb_hpa_check.py', 'ismb_collect_numbers.py', 'figures_ismb27.py', 'plm_deep_stage_data.py', 'plm_deep_analysis.py', 'ismb_context_alone.py', 'build_ismb_release.py']
GAIVI = os.path.join(P['project_root'], 'gaivi', 'GAIVI_PLM')
DEEP_STAGE = os.path.join(P['project_root'], 'gaivi', 'GAIVI_PLM_DEEP')
LICENSE = open(os.path.join(P['project_root'], 'release', 'kdd27-trust', 'LICENSE')).read() if os.path.exists(os.path.join(P['project_root'], 'release', 'kdd27-trust', 'LICENSE')) else None
PAPER_SOURCES = ('summary_hardened.json', 'summary_order.json', 'plm/summary_plm', 'plm/summary_family', 'disorder/summary_control', 'idr_labels/', 'plm/summary_mech_attribution_8M')


DEEP_README = """# Shallow and deep networks on per-residue embeddings

The paper reads every embedding with a linear probe. This job tests whether that choice understates what the embeddings hold, by reading the per-residue embeddings of the last layer of ESM-2 with 8 and 150 million parameters with two networks.

| Network | Pooling | Head | Learning rate, epochs |
|---|---|---|---|
| shallow | mean over residues, joined with the 21 composition features | Linear(D+21, 128), SiLU, Dropout 0.1, Linear(128, 379) | 3e-3, up to 200 |
| deep | attention pooling by one learned query, joined with the composition features | Linear(D+21, 512), four residual blocks, LayerNorm, Linear(512, 128), SiLU, Linear(128, 379) | 1e-3, up to 300 |

Each network predicts all 379 Gene Ontology terms at once, uses the outer folds of the linear probes (five folds grouped by protein cluster, stored in `data/probe_data.npz`), holds out 10 percent of the training clusters for early stopping, and is trained with three seeds. The controls are the scrambled copy of every sequence, the same two networks on composition alone (the last line of `jobs.tsv`), and ESM-2 with 8 million parameters and random weights.

## Files

- `data/sequences.csv` and `data/probe_data.npz` hold the regions, composition, labels, folds and cluster ids, and `code/scripts/plm_deep_stage_data.py` rebuilds the second file.
- `code/embed_residues.py` writes the per-residue embeddings (one float16 array plus offsets, 1.4 GB for 8M and 2.8 GB for 150M per variant).
- `code/probe_deep.py` trains the networks and writes the out-of-fold scores. `code/task.sh` is one array task, and `jobs.tsv` lists the seven tasks.
- `setup_env.sh` and `submit.sh` set up the environment and submit the array on a Slurm cluster with GPUs.

## Run

1. Place the model folders from Hugging Face (`facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t30_150M_UR50D`) in `models/`.
2. `bash setup_env.sh` once, then `bash submit.sh test` (200 regions, 40 terms, 5 epochs, one seed), then `bash submit.sh`. Finished embeddings and folds are skipped, so a resubmitted job resumes.
3. Copy the `oof_*.npz` files to `results/pilot_composition/plm/deep/` and run `python code/scripts/plm_deep_analysis.py` from the repository root.
"""

def clean(text: str) -> str:
    """Remove personal paths and the working titles of unrelated projects from a copied text file."""
    text = text.replace('$PROJECT', '$PROJECT')
    text = re.sub(r'~/\s\'"]+', '~', text)
    text = re.sub(r'/general/$USER/\s\'"]+', '/general/$USER', text)
    text = re.sub(r'PILOT \(not part of the KDD paper\): ', '', text)
    text = re.sub(r'PILOT \(not part of the KDD paper\)\.? ?', '', text)
    text = re.sub(r'^PILOT: ', '', text, flags=re.M)
    return text


def copy_clean(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        txt = open(src).read()
    except UnicodeDecodeError:
        shutil.copy(src, dst)
        return
    open(dst, 'w').write(clean(txt))


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    # code
    for s in SCRIPTS:
        copy_clean(os.path.join(ROOT, 'scripts', s), os.path.join(OUT, 'code', 'scripts', s))
    pl = os.path.join(OUT, 'code', 'scripts', 'pilot_plm.py')
    t = open(pl).read()
    t = re.sub(r"NAS_ESM = '[^']*'", "NAS_ESM = os.environ.get('ESM2_DIR', os.path.join(P['project_root'], 'external', 'esm2'))   # folders esm2_t12_35M_UR50D, esm2_t30_150M_UR50D", t)
    open(pl, 'w').write(t)
    os.makedirs(os.path.join(OUT, 'code', 'configs'))
    open(os.path.join(OUT, 'code', 'configs', 'paths.yaml'), 'w').write(
        '# Run every script from the repository root, for example: python code/scripts/pilot_plm.py --stage probe\n'
        'results_root: results\nproject_root: .\n')
    if os.path.isdir(os.path.join(GAIVI, 'code')):
        for f in os.listdir(os.path.join(GAIVI, 'code')):
            if not f.startswith('._') and os.path.isfile(os.path.join(GAIVI, 'code', f)):
                copy_clean(os.path.join(GAIVI, 'code', f), os.path.join(OUT, 'code', 'gaivi', f))
        for f in ('setup_env.sh', 'check_cache.sh', 'submit.sh', 'jobs.tsv'):
            if os.path.exists(os.path.join(GAIVI, f)):
                copy_clean(os.path.join(GAIVI, f), os.path.join(OUT, 'code', 'gaivi', f))
    # shallow and deep networks on per-residue embeddings (GAIVI_PLM_DEEP stage)
    if os.path.isdir(DEEP_STAGE):
        gd = os.path.join(OUT, 'code', 'gaivi_deep')
        for f in ('embed_residues.py', 'probe_deep.py', 'task.sh'):
            copy_clean(os.path.join(DEEP_STAGE, 'code', f), os.path.join(gd, 'code', f))
        for f in ('setup_env.sh', 'submit.sh', 'jobs.tsv'):
            copy_clean(os.path.join(DEEP_STAGE, f), os.path.join(gd, f))
        for f in ('task.sh',):
            os.chmod(os.path.join(gd, 'code', f), 0o755)
        for f in ('setup_env.sh', 'submit.sh'):
            os.chmod(os.path.join(gd, f), 0o755)
        pd_ = os.path.join(gd, 'code', 'probe_deep.py')
        txt = open(pd_).read()
        txt, k = re.subn(r'The heads follow .*? across papers:', 'The two heads are', txt)
        assert k == 1
        open(pd_, 'w').write(txt)
        os.makedirs(os.path.join(gd, 'data'))
        for f in ('sequences.csv', 'probe_data.npz'):
            shutil.copy(os.path.join(DEEP_STAGE, 'data', f), os.path.join(gd, 'data', f))
        open(os.path.join(gd, 'README.md'), 'w').write(DEEP_README)
        sd = os.path.join(OUT, 'code', 'scripts', 'plm_deep_stage_data.py')
        txt = open(sd).read()
        txt, k = re.subn(r"STAGE = '[^']*'", "STAGE = os.path.join(os.path.dirname(HERE), 'gaivi_deep')", txt)
        assert k == 1
        open(sd, 'w').write(txt)
    # inputs in the layout the scripts expect
    rp = os.path.join(OUT, 'results', 'pilot_composition')
    os.makedirs(rp)
    for f in ('regions.csv', 'labels.npy', 'terms.csv', 'protein_clusters.csv'):
        shutil.copy(os.path.join(PC, f), os.path.join(rp, f))
    os.makedirs(os.path.join(rp, 'disorder'))
    shutil.copy(os.path.join(PC, 'disorder', 'meta_regions.csv'), os.path.join(rp, 'disorder', 'meta_regions.csv'))
    reg = pd.read_csv(os.path.join(R, 'kdd27', 'regions', 'regions.tsv'), sep='\t', keep_default_na=False)
    keep = pd.read_csv(os.path.join(PC, 'regions.csv'), usecols=['name']).name
    reg = reg[reg.name.isin(keep)][['name', 'accession', 'start', 'end', 'protein_length']]
    os.makedirs(os.path.join(OUT, 'results', 'kdd27', 'regions'))
    reg.to_csv(os.path.join(OUT, 'results', 'kdd27', 'regions', 'regions.tsv'), sep='\t', index=False)
    for d in ('uniprot_features', 'uniprot_families'):
        shutil.copytree(os.path.join(P['project_root'], 'external', d), os.path.join(OUT, 'external', d), ignore=shutil.ignore_patterns('._*'))
    # result tables behind the paper
    tb = os.path.join(OUT, 'tables')
    os.makedirs(tb)
    plm = os.path.join(PC, 'plm')
    for src, dst in (('auc_plm.csv', 'per_term_auc_esm2_8M.csv'), ('auc_plm_35M.csv', 'per_term_auc_esm2_35M.csv'), ('auc_plm_150M.csv', 'per_term_auc_esm2_150M.csv'),
                     ('auc_plm_650M.csv', 'per_term_auc_esm2_650M.csv'), ('auc_plm_prott5.csv', 'per_term_auc_prott5_xl.csv'), ('auc_plm_8M-rand.csv', 'per_term_auc_esm2_8M_random_init.csv')):
        shutil.copy(os.path.join(plm, src), os.path.join(tb, dst))
    shutil.copy(os.path.join(PC, 'auc_hardened.csv'), os.path.join(tb, 'per_term_auc_length_composition_patterning.csv'))   # folds grouped by protein cluster, the baseline of the paper
    shutil.copy(os.path.join(PC, 'auc_order.csv'), os.path.join(tb, 'per_term_auc_hand_built_features.csv'))
    for f in ('summary_hardened.json', 'summary_order.json'):
        shutil.copy(os.path.join(PC, f), os.path.join(tb, f))
    for f in sorted(os.listdir(plm)):
        if re.fullmatch(r'summary_plm(_[0-9A-Za-z-]+)?\.json|summary_family_[0-9A-Za-z]+\.csv|summary_mech_attribution_8M\.csv', f):
            shutil.copy(os.path.join(plm, f), os.path.join(tb, f))
    for f in sorted(os.listdir(os.path.join(PC, 'disorder'))):
        if f.startswith('summary_control') and f.endswith('.csv'):
            shutil.copy(os.path.join(PC, 'disorder', f), os.path.join(tb, f))
    for f in ('summary_context_alone.csv', 'auc_context_alone.csv'):
        shutil.copy(os.path.join(PC, 'disorder', f), os.path.join(tb, f))
    for f in ('summary_idr_labels_8M.csv', 'per_label_8M.csv'):
        shutil.copy(os.path.join(PC, 'idr_labels', f), os.path.join(tb, f))
    for f in ('summary_aupr.csv', 'aupr_per_term.csv'):
        shutil.copy(os.path.join(plm, f), os.path.join(tb, f))
    shutil.copy(os.path.join(PC, 'table1.csv'), os.path.join(tb, 'table1.csv'))
    fm = os.path.join(plm, 'function_map')
    shutil.copy(os.path.join(plm, 'hpa_check.csv'), os.path.join(tb, 'hpa_check.csv'))
    for f in ('summary_motifs.csv', 'motif_per_term.csv'):
        shutil.copy(os.path.join(plm, f), os.path.join(tb, f))
    deep = os.path.join(plm, 'deep')
    if os.path.isdir(deep):
        for f in ('summary_deep.csv', 'summary_deep.json'):
            shutil.copy(os.path.join(deep, f), os.path.join(tb, f))
        Ylab = np.load(os.path.join(PC, 'labels.npy')).astype(np.float64)
        npos = Ylab.sum(0)
        cols = {'term': pd.read_csv(os.path.join(PC, 'terms.csv')).name}
        for f in sorted(os.listdir(deep)):
            if f.startswith('oof_') and f.endswith('.npz'):
                S = np.load(os.path.join(deep, f))['scores']
                a = []
                for s in range(S.shape[0]):
                    rk = S[s].argsort(0).argsort(0).astype(np.float64) + 1
                    a.append(((rk * Ylab).sum(0) - npos * (npos + 1) / 2) / (npos * (len(Ylab) - npos)))
                cols[f[4:-4]] = np.mean(a, 0)
        pd.DataFrame(cols).to_csv(os.path.join(tb, 'per_term_auc_networks.csv'), index=False)
    for f in ('summary_length40_150M.csv', 'summary_length40_prott5.csv'):
        shutil.copy(os.path.join(plm, f), os.path.join(tb, f))
    for f in ('terms_function_map.csv', 'composition_coefficients.csv'):
        shutil.copy(os.path.join(fm, f), os.path.join(tb, f))
    r = np.load(os.path.join(fm, 'roc_selected.npz'))
    termtab = pd.read_csv(os.path.join(fm, 'terms_function_map.csv'))
    rows = []
    for j in r['terms']:
        for nm in ('comp', 'prott5'):
            rows += [{'term': termtab.name.iloc[int(j)], 'feature_set': nm, 'false_positive_rate': a, 'true_positive_rate': b} for a, b in zip(r[f'{int(j)}_{nm}_fpr'], r[f'{int(j)}_{nm}_tpr'])]
    pd.DataFrame(rows).to_csv(os.path.join(tb, 'roc_selected_terms.csv'), index=False)
    z = np.load(os.path.join(plm, 'attribution_example_8M.npz'))
    pd.DataFrame({'position': np.arange(1, len(str(z['seq'])) + 1), 'residue': list(str(z['seq'])), 'in_annotated_motif': z['inside'], 'contribution_annotated': z['c_orig'],
                  'residue_after_shuffle': list(str(z['shuf'])), 'contribution_after_shuffle': z['c_shuf']}).to_csv(os.path.join(tb, 'attribution_example_p04637.csv'), index=False)
    pd.DataFrame({'region_length': z['all_len'].astype(int), 'attribution_auc_embedding': z['all_auc_emb'], 'attribution_auc_composition': z['all_auc_comp']}).to_csv(os.path.join(tb, 'attribution_auc_per_region_nls.csv'), index=False)
    nl = pd.read_csv(os.path.join(os.path.dirname(R), 'manuscript', 'ismb27', 'numbers_long.csv'))
    nl = nl[nl.source.apply(lambda s: any(s.startswith(p) or s == p for p in ('summary_hardened.json', 'summary_order.json', 'plm/summary_plm_', 'plm/summary_plm.json', 'plm/summary_family',
                                                                          'disorder/summary_control', 'idr_labels/', 'plm/summary_mech_attribution_8M')) and 'planted' not in s)]
    nl.to_csv(os.path.join(tb, 'numbers_long.csv'), index=False)
    # figures
    figs = os.path.join(P['project_root'], 'manuscript', 'ismb27', 'figs')
    if os.path.isdir(figs):
        os.makedirs(os.path.join(OUT, 'figures'))
        for f in sorted(os.listdir(figs)):
            if f.endswith('.pdf') and not f.startswith('._'):
                shutil.copy(os.path.join(figs, f), os.path.join(OUT, 'figures', f))
        jf = os.path.join(P['project_root'], 'manuscript', 'jcim', 'figs')
        for f in sorted(os.listdir(jf)):
            if re.fullmatch(r'fig_\w+_ext\.pdf', f):   # lower panels added in the journal version
                shutil.copy(os.path.join(jf, f), os.path.join(OUT, 'figures', f))
    open(os.path.join(OUT, '.gitignore'), 'w').write('._*\n__pycache__/\n*.pyc\n.DS_Store\nresults/pilot_composition/plm/\n')
    if LICENSE:
        open(os.path.join(OUT, 'LICENSE'), 'w').write(LICENSE)
    n_reg = len(keep)
    open(os.path.join(OUT, 'README.md'), 'w').write(f"""# idr-language-model-probes

Code and result tables for the paper "Protein Language Models Carry Functional Information in Human Disordered Regions Beyond Composition".

The paper asks how much of the function class of a human intrinsically disordered region (IDR) can be read from composition, from hand-built order features and from the
embeddings of protein language models (ESM-2 with 8, 35, 150 and 650 million parameters, and ProtT5-XL-UniRef50), with linear probes, and with shallow and deep networks on the per-residue embeddings, on {n_reg:,} regions and 379 Gene Ontology terms.

Code is released under the MIT license (see `LICENSE`). The tables are derived from public sequences and annotations (UniProt and the Gene Ontology, CC BY 4.0).

## Layout

| Folder | What it holds |
|---|---|
| `tables/` | every result table behind the paper (see the map below) |
| `figures/` | the vector files of the figures, and `fig_*_ext.pdf`, the lower panels of the journal version (Figure 1d to 1f among them) |
| `results/pilot_composition/` | inputs in the layout the scripts expect: `regions.csv` (region name, UniProt accession, log length, sequence), `labels.npy` (regions x 379 Gene Ontology terms, propagated), `terms.csv`, `protein_clusters.csv` (MMseqs2 clusters at 30 percent identity), `disorder/meta_regions.csv` (metapredict summaries) |
| `results/kdd27/regions/regions.tsv` | start, end and protein length of every region (the folder name is historical) |
| `external/` | the UniProt feature and protein-family tables used for the region-level labels and the family holdout, with their source notes |
| `code/scripts/` | the analysis scripts as used. Run them from the repository root, for example `python code/scripts/pilot_plm.py --stage probe` |
| `code/gaivi/` | the GPU job that embeds the sequences with every model |
| `code/gaivi_deep/` | the GPU job that trains shallow and deep networks on per-residue embeddings (see its `README.md`) |
| `code/configs/paths.yaml` | relative paths, so the scripts find `results/` and `external/` |

## Map from the paper to the tables

| Paper | Table |
|---|---|
| Table 1 | `table1.csv` (every column), built by `code/scripts/ismb_table1.py` from the files below |
| Table 1, hand-built features | `summary_hardened.json`, `summary_order.json`, `per_term_auc_length_composition_patterning.csv`, `per_term_auc_hand_built_features.csv` |
| Table 1, language models | `summary_plm.json`, `summary_plm_35M.json`, `summary_plm_150M.json`, `summary_plm_650M.json`, `summary_plm_prott5.json` (gain over composition and over the scrambled copy), per-term AUCs in `per_term_auc_*.csv` |
| Table 1 and Figure 1b and 1c | the files above and `summary_aupr.csv`, `aupr_per_term.csv` |
| Table 1 and Figure 1, known motifs and repeats | `summary_motifs.csv`, `motif_per_term.csv` (counts of the motif patterns of the cited functional map, whose list is not redistributed) |
| Random-initialization control | `summary_plm_8M-rand.json`, `per_term_auc_esm2_8M_random_init.csv` |
| Protein context alone (Results, Figure 5d and Table S13 of the journal version) | `summary_context_alone.csv` (median AUC with a bootstrap interval for region length, composition, three protein-level numbers, region disorder scores, protein context and their combinations with composition and the ESM-2 150M embedding), per-term AUCs in `auc_context_alone.csv` |
| Readout by shallow and deep networks (Results and Figure 1f) | `summary_deep.csv`, `summary_deep.json` (gain over composition, over the same network on composition alone, over the scrambled copy and over random weights, with bootstrap intervals), per-term AUCs in `per_term_auc_networks.csv` |
| Figure 2, composition signatures | `composition_coefficients.csv`, `terms_function_map.csv` (AUCs of composition and ProtT5) |
| Figure 3, per-term gains | `per_term_auc_*.csv` |
| Figure 4, reliability, ROC curves, known and new regions | `terms_function_map.csv` (AUC, PPV, known and new counts per term), `roc_selected_terms.csv` |
| Atlas check of the new regions (Results, section on language model embeddings) | `hpa_check.csv` (AUC of the ProtT5 and composition scores for Human Protein Atlas localization among proteins without the term, and the share placed in the compartment among flagged proteins) |
| Figure 5, family holdout and protein context | `summary_family_*.csv`, `summary_control*.csv` (rows `plm+disorder minus comp+disorder` and `comp+disorder minus comp`), and `summary_length40_150M.csv`, `summary_length40_prott5.csv` (regions of at least 40 residues) |
| Figure 6, region-level labels and motif tests | `per_label_8M.csv`, `summary_idr_labels_8M.csv`, `summary_mech_attribution_8M.csv` |
| Figure 7 | `attribution_example_p04637.csv` (a and b), `attribution_auc_per_region_nls.csv` (c) |
| every number quoted in the text | `numbers_long.csv` (source file, entry, value) |

## Rebuilding

1. Embeddings. `code/gaivi/embed.py` writes the mean-pooled last-layer embedding of every region and of one scrambled copy for each model. It needs a GPU for the 650M and ProtT5 models. The scripts read the files as `results/pilot_composition/plm/<model>_real.npz` and `<model>_scr.npz`.
   Model weights come from Hugging Face (`facebook/esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, `Rostlab/prot_t5_xl_half_uniref50-enc`). Set `ESM2_DIR` to the folder with the 35M and 150M checkpoints.
2. Probes. `python code/scripts/pilot_composition_patterning.py --stage composition`, then `--stage hardened` and `--stage order`, then `python code/scripts/pilot_plm.py --stage probe`.
   AUPR. `python code/scripts/ismb_aupr.py` repeats these probes for every feature set and stores the average precision of every term. `python code/scripts/ismb_table1.py` assembles Table 1 from the result files.
   Function classes. `python code/scripts/ismb_function_map.py` computes the out-of-fold scores of composition and the ProtT5 embedding and from them the per-term AUC, PPV at the G-mean threshold, known and new regions, ROC curves and the composition coefficients.
   Known motifs. `python code/scripts/ismb_motif_features.py --motifs <path to MOTIFS.txt>` counts the matches of the motif and repeat patterns in every region and fits the same probe. The file is `src/utils/parameters/MOTIFS.txt` of https://github.com/IPritisanac/IDR_ES (GPL-3.0) and is not shipped here.
   Atlas check. `python code/scripts/ismb_hpa_check.py --hpa <path to subcellular_location.tsv>` needs the subcellular location file of https://www.proteinatlas.org/download/tsv/subcellular_location.tsv.zip, which is not shipped here.
3. Controls. `ismb_length_cutoff.py --size <model>` repeats the 150M and ProtT5 comparison within regions of at least 40 residues. `pilot_disorder_control.py --size <model>` (needs `disorder/meta_regions.csv`, rebuilt by `pilot_disorder_scores.py` from the proteome FASTA with metapredict), `pilot_family_holdout.py --size <model>` (needs `mmseqs`).
4. Region-level labels and motif tests. `pilot_idr_labels.py`, `pilot_mech_attribution.py --size 8M`, `ismb_attribution_example.py`.
5. Networks. `python code/scripts/plm_deep_stage_data.py` rewrites the inputs of the GPU job in `code/gaivi_deep/data/`. After the job (see `code/gaivi_deep/README.md`), `python code/scripts/plm_deep_analysis.py` computes the gains from the out-of-fold scores, which are not shipped (about 1.3 GB).
6. Protein context alone. `python code/scripts/ismb_context_alone.py` fits probes on the protein-level numbers and on their combinations with composition and the ESM-2 150M embedding (needs `disorder/meta_regions.csv` and the 150M embedding file).
7. Numbers and figures. `ismb_collect_numbers.py`, `figures_ismb27.py`.

Check. Rebuilding the composition baseline from the shipped inputs gives a median AUC of 0.6045 over the 379 terms, as in `summary_hardened.json`, and the per-term AUCs agree with `per_term_auc_length_composition_patterning.csv` to within 0.002 for 368 of 379 terms (at most 0.007), the rest being numerical noise of the solver.

The inputs of the label stage (`--stage labels` of `pilot_composition_patterning.py`) are the Gene Ontology file `go-basic.obo` of July 26, 2026 and the UniProt annotation file of release 2026_04, which are public. Its outputs are shipped here.

## Requirements

Python with NumPy, pandas, SciPy, scikit-learn, PyTorch, Transformers and PyYAML, MMseqs2 for the clusters, and metapredict version 3 for disorder scores. ProtT5-XL-UniRef50 has no license on its model card.
""")
    print('release folder:', OUT)


if __name__ == '__main__':
    main()
