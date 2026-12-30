# Shallow and deep networks on per-residue embeddings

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
