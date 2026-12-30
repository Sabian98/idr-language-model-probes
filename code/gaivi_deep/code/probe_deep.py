"""
Shallow and deep probes on frozen per-residue embeddings, one multi-task network over the 379 Gene Ontology terms, out-of-fold scores for every region.

The two heads are
  shallow   mean over residues, concatenated with the 21 composition features, then Linear(D+21, 128) - SiLU - Dropout(0.1) - Linear(128, terms)
  deep      attention pooling by one learned query, concatenated with composition, Linear(D+21, 512), four residual blocks
            (LayerNorm - Linear - SiLU - Dropout - Linear), then LayerNorm - Linear(512, 128) - SiLU - Linear(128, terms)
Inputs: --inputs embcomp (embedding and composition, the "comp + plm" set of the linear probes) or --inputs comp (composition only, the same head
with the embedding removed, which is the control for extra capacity). Folds are the outer GroupKFold(5) over protein clusters stored in
probe_data.npz, so every region is scored by a network that never saw its protein cluster. Inside each training set, 10 percent of the clusters
are held out for early stopping (patience on a three-epoch moving average of the validation loss). Embeddings are standardized per dimension with
training-fold statistics, composition likewise. Loss is binary cross-entropy averaged over regions and terms, AdamW (weight decay 1e-4), cosine
schedule, gradient clipping at 1. Learning rate 3e-3 and up to 200 epochs for the shallow head, 1e-3 and 300 epochs for the deep head.

Output <out>/oof_<name>.npz with scores (seeds x regions x terms, float32 logits), best_epoch (seeds x folds), per-seed pooled median AUC.
Fold-level partial files let a resubmitted job resume.

    python probe_deep.py --data ../data/probe_data.npz --emb-dir OUT --tag esm2_8M --variant real --probe deep --out OUT
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SETTINGS = {'shallow': dict(lr=3e-3, epochs=200, patience=20), 'deep': dict(lr=1e-3, epochs=300, patience=30)}


class ResBlock(nn.Module):
    def __init__(self, h, dropout):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(dropout), nn.Linear(h, h))

    def forward(self, x):
        return x + self.block(x)


class Head(nn.Module):
    def __init__(self, probe, d, c, n_out, dropout=0.1):
        super().__init__()
        self.probe, self.d = probe, d
        if probe == 'shallow':
            self.net = nn.Sequential(nn.Linear(d + c, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, n_out))
        else:
            self.attn_q = nn.Linear(d, 1, bias=False) if d else None
            self.proj_in = nn.Linear(d + c, 512)
            self.blocks = nn.Sequential(*[ResBlock(512, dropout) for _ in range(4)])
            self.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, n_out))

    def forward(self, x, mask, comp):
        if self.d:
            if self.probe == 'shallow':
                m = mask.unsqueeze(-1)
                pooled = (x * m).sum(1) / m.sum(1)
            else:
                s = self.attn_q(x).squeeze(-1).masked_fill(mask == 0, -1e9)
                pooled = (torch.softmax(s, dim=-1).unsqueeze(-1) * x).sum(1)
            z = torch.cat([pooled, comp], 1)
        else:
            z = comp
        if self.probe == 'shallow':
            return self.net(z)
        return self.out(self.blocks(self.proj_in(z)))


class Store:
    """Per-residue embeddings of all regions on the device (float16), gathered and padded per batch."""

    def __init__(self, emb_path, off_path, device, limit):
        self.device = device
        if emb_path is None:
            self.flat, self.off, self.d = None, None, 0
            return
        flat = np.load(emb_path, mmap_mode='r')
        off = np.load(off_path)
        if limit:
            off = off[:limit + 1]
            flat = flat[:off[-1]]
        self.flat = torch.from_numpy(np.ascontiguousarray(flat)).to(device)
        self.off = torch.from_numpy(off).to(device)
        self.d = self.flat.shape[1]

    def batch(self, idx, mu, sd):
        o = self.off[idx]
        n = self.off[idx + 1] - o
        ar = torch.arange(int(n.max()), device=self.device)
        mask = ar[None, :] < n[:, None]
        pos = (o[:, None] + ar[None, :]).clamp_(max=self.flat.shape[0] - 1)
        x = (self.flat[pos].float() - mu) / sd
        return x * mask.unsqueeze(-1), mask.float()

    def stats(self, idx, rng, n_regions=2000):
        take = rng.choice(idx, min(n_regions, len(idx)), replace=False)
        off = self.off.cpu().numpy()
        rows = torch.from_numpy(np.concatenate([np.arange(off[i], off[i + 1]) for i in take])).to(self.device)
        x = self.flat[rows].float()
        return x.mean(0), x.std(0).clamp_min(1e-4)


def pooled_auc(S, Y):
    """AUC of every term from scores (regions x terms); NaN where a term lacks positives or negatives."""
    ranks = S.argsort(0).argsort(0).astype(np.float64) + 1
    npos = Y.sum(0).astype(np.float64)
    nneg = len(Y) - npos
    with np.errstate(divide='ignore', invalid='ignore'):
        return ((ranks * Y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)


def fit_predict(a, store, comp, Y, fold, cluster, k, seed, device):
    cfg = SETTINGS[a.probe]
    epochs = a.max_epochs or cfg['epochs']
    rng = np.random.default_rng(10_000 * seed + k)
    tr_all = np.where(fold != k)[0]
    te = np.where(fold == k)[0]
    cl = np.unique(cluster[tr_all])
    val_cl = rng.choice(cl, max(1, int(round(0.1 * len(cl)))), replace=False)
    isval = np.isin(cluster[tr_all], val_cl)
    va, tr = tr_all[isval], tr_all[~isval]
    cm, cs = comp[tr].mean(0), comp[tr].std(0) + 1e-6
    comp_t = torch.tensor((comp - cm) / cs, dtype=torch.float32, device=device)
    mu = sd = None
    if store.d:
        mu, sd = store.stats(tr, rng)
    Yt = torch.tensor(Y, dtype=torch.float32, device=device)
    torch.manual_seed(1000 * seed + k)
    model = Head(a.probe, store.d, comp.shape[1], Y.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def run(idx):
        idx_t = torch.as_tensor(idx, device=device)
        if store.d:
            x, m = store.batch(idx_t, mu, sd)
        else:
            x = m = None
        return model(x, m, comp_t[idx_t])

    def predict(idx, bs=256):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), bs):
                out.append(run(idx[s:s + bs]))
        return torch.cat(out) if out else torch.zeros((0, Y.shape[1]), device=device)

    best, wait, best_ep, recent, state = float('inf'), 0, 0, [], None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), a.bs):
            ix = perm[s:s + a.bs]
            if len(ix) < 2:
                continue
            loss = F.binary_cross_entropy_with_logits(run(ix), Yt[torch.as_tensor(ix, device=device)])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vl = float(F.binary_cross_entropy_with_logits(predict(va), Yt[torch.as_tensor(va, device=device)])) if len(va) else 0.0
        recent = (recent + [vl])[-3:]
        sm = sum(recent) / len(recent)
        if sm < best:
            best, wait, best_ep = sm, 0, ep + 1
            state = {n: p.detach().clone() for n, p in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg['patience']:
                break
    model.load_state_dict(state)
    return te, predict(te).float().cpu().numpy(), best_ep, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--emb-dir')
    ap.add_argument('--tag', default='none')
    ap.add_argument('--variant', default='none')
    ap.add_argument('--probe', required=True, choices=['shallow', 'deep'])
    ap.add_argument('--inputs', default='embcomp', choices=['embcomp', 'comp'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--max-epochs', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='first N regions only (local test)')
    ap.add_argument('--max-terms', type=int, default=0, help='first N terms only (local test)')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = f'{a.tag}_{a.variant}_{a.probe}_{a.inputs}'
    final = os.path.join(a.out, f'oof_{name}.npz')
    if os.path.exists(final):
        print('already done:', final)
        return
    os.makedirs(os.path.join(a.out, 'partial'), exist_ok=True)
    D = np.load(a.data)
    comp, Y, fold, cluster = D['comp'], D['Y'], D['fold'], D['cluster']
    if a.limit:
        comp, Y, fold, cluster = comp[:a.limit], Y[:a.limit], fold[:a.limit], cluster[:a.limit]
    if a.max_terms:
        Y = Y[:, :a.max_terms]
    if a.inputs == 'embcomp':
        p = os.path.join(a.emb_dir, f'res_{a.tag}_{a.variant}')
        store = Store(p + '.npy', p + '_offsets.npy', device, a.limit)
    else:
        store = Store(None, None, device, 0)
    n, n_terms = Y.shape
    print(f'{name}: {n} regions, {n_terms} terms, embedding dim {store.d}, device {device}', flush=True)
    scores = np.full((a.seeds, n, n_terms), np.nan, np.float32)
    best_ep = np.zeros((a.seeds, 5), np.int32)
    t0 = time.time()
    for seed in range(a.seeds):
        for k in range(5):
            part = os.path.join(a.out, 'partial', f'{name}_s{seed}_f{k}.npz')
            if os.path.exists(part):
                z = np.load(part)
                te, sc, ep = z['te'], z['scores'], int(z['best_epoch'])
            else:
                te, sc, ep, val = fit_predict(a, store, comp, Y, fold, cluster, k, seed, device)
                np.savez(part, te=te, scores=sc, best_epoch=ep, val_loss=val)
            scores[seed][te] = sc
            best_ep[seed, k] = ep
            print(f'  seed {seed} fold {k}: best epoch {ep}, {time.time() - t0:.0f}s', flush=True)
        auc = pooled_auc(scores[seed], Y)
        print(f'  seed {seed}: pooled out-of-fold AUC, median over terms {np.nanmedian(auc):.4f}, mean {np.nanmean(auc):.4f}', flush=True)
    np.savez(final, scores=scores, best_epoch=best_ep, seeds=a.seeds, probe=a.probe, inputs=a.inputs, tag=a.tag, variant=a.variant)
    print('wrote', final)


if __name__ == '__main__':
    main()
