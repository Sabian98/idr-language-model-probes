# idr-language-model-probes

Code and result tables for the paper "Protein Language Models Carry Functional Information in Human Disordered Regions Beyond Composition".

The paper asks how much of the function class of a human intrinsically disordered region (IDR) can be read from composition, from hand-built order features and from the
embeddings of protein language models (ESM-2 with 8, 35, 150 and 650 million parameters, and ProtT5-XL-UniRef50), with linear probes, and with shallow and deep networks on the per-residue embeddings, on 20,718 regions and 379 Gene Ontology terms.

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
