import argparse
import json
import pathlib
import sys
import numpy as np
import pandas as pd
import torch
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd
from hct.baselines import REGISTRY, aux_loss
from hct.metrics import score
from hct.model import anchored_logits, ordinal_loss, relevance
TR = ROOT / 'results' / 'transfer'
CFG = dict(d=128, drop=0.2, lr=0.0003, wd=0.05, epochs=30, bs=32, max_photos=48, test_max_photos=256, q=0.75, rel='none', rho=0.0, view='whole', probe='both', branch='maxpool', lam=0.5)

def photo_table(probe='both'):
    (idx, D, S) = hd.load_views()
    keep = hd.photo_mask(idx, S)
    T = np.load(TR / ('photo_outputs.npz' if probe == 'both' else f'photo_outputs_{probe}.npz'))
    return (idx, keep, D, S, T)

class Pool:

    def __init__(self, cfg):
        self.cfg = cfg
        (idx, keep, D, S, T) = photo_table(cfg.get('probe', 'both'))
        self.idx = idx
        self.keep = keep
        self.X = np.concatenate([np.asarray(D[:, 0], np.float32), np.asarray(S[:, 0], np.float32)], 1)
        v = 0 if cfg['view'] == 'whole' else slice(None)
        exc = T['exceed'][:, v] if T['exceed'].ndim == 3 else T['exceed']
        self.exc = exc if exc.ndim == 2 else exc.max(1)
        self.T = np.concatenate([T[k][:, 0] if T[k].ndim == 3 else T[k] for k in ('exceed', 'level', 'component', 'scene', 'spall', 'collapse', 'state')], 1).astype(np.float32)
        self.comp = T['component'][:, 0] if T['component'].ndim == 3 else T['component']
        self.scene = T['scene'][:, 0] if T['scene'].ndim == 3 else T['scene']
        g = idx[keep].groupby('building_id').indices
        kept = np.where(keep)[0]
        self.photos = {b: kept[i] for (b, i) in g.items()}

    def table(self, t):
        t = t[t.building_id.isin(self.photos)].reset_index(drop=True)
        zA = np.zeros((len(t), 2, 3), np.float32)
        for (i, b) in enumerate(t.building_id):
            p = self.photos[b]
            for (j, f) in enumerate(hd.FIELDS):
                w = relevance(self.comp[p], self.scene[p], f, self.cfg['rel'])
                zA[i, j] = anchored_logits(self.exc[p], w, self.cfg['q'])
        return (t, zA)

def bag(pool, t, rows, maxp, rng, feats):
    ps = [pool.photos[t.building_id[r]] for r in rows]
    n = max(1, min(maxp, max((len(p) for p in ps))))
    I = np.full((len(rows), n), len(feats) - 1, np.int64)
    for (k, p) in enumerate(ps):
        if len(p) > n:
            p = rng.choice(p, n, replace=False)
        I[k, :len(p)] = p
    I = torch.from_numpy(I).cuda()
    return (feats[I], I != len(feats) - 1)

def standardize(pool, train_rows_photos, use_T):
    F = np.concatenate([pool.X, pool.T], 1) if use_T else pool.X
    (mu, sd) = (F[train_rows_photos].mean(0), F[train_rows_photos].std(0) + 1e-06)
    Ft = torch.from_numpy(((F - mu) / sd).astype(np.float32)).cuda()
    return torch.cat([Ft, torch.zeros(1, Ft.shape[1], device='cuda')])

def train_mil(name, pool, t, zA, tr, te, cfg, seed, transfer):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    feats = standardize(pool, np.concatenate([pool.photos[b] for b in t.building_id[tr]]), transfer)
    net = REGISTRY[name](feats.shape[1], d=cfg['d'], drop=cfg['drop'], n_z=3 if transfer else 0).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    Y = torch.tensor(t[hd.FIELDS].values, dtype=torch.float32).cuda()
    Z = torch.from_numpy(np.ascontiguousarray(zA[:, 0])).cuda()
    for ep in range(cfg['epochs']):
        net.train()
        perm = rng.permutation(tr)
        for k in range(0, len(perm), cfg['bs']):
            rows = perm[k:k + cfg['bs']]
            (X, M) = bag(pool, t, rows, cfg['max_photos'], rng, feats)
            z = net(X, M, Z[rows] if transfer else None)
            loss = ordinal_loss(z[:, 0], Y[rows, 0]) + aux_loss(net, Y[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    out = np.zeros((len(te), 2, 3), np.float32)
    with torch.no_grad():
        for k in range(0, len(te), 16):
            rows = te[k:k + 16]
            (X, M) = bag(pool, t, rows, cfg['test_max_photos'], np.random.default_rng(0), feats)
            out[k:k + 16] = net(X, M, Z[rows] if transfer else None).cpu().numpy()
    return out

def image_level(pool, t, rule, lv=None):
    out = np.zeros((len(t), 2, 3), np.float32)
    lv = pool.T[:, 3:7] if lv is None else lv
    for (i, b) in enumerate(t.building_id):
        p = lv[pool.photos[b]]
        if rule == 'mean':
            c = p.mean(0)
        elif rule == 'max':
            g = p.argmax(1).max()
            c = np.eye(4)[g]
        else:
            n = np.bincount(p.argmax(1), minlength=4)
            c = np.eye(4)[3 - int(np.argmax(n[::-1]))]
        exc = np.clip(np.array([c[k:].sum() for k in (1, 2, 3)]), 0.0001, 1 - 0.0001)
        out[i] = np.log(exc / (1 - exc))[None]
    return out

def bayes_fusion(pool, t, cfg):
    (ta, tb) = (cfg.get('ta', 0.5), cfg.get('tb', 0.5))
    out = np.zeros((len(t), 2, 3), np.float32)
    for (i, b) in enumerate(t.building_id):
        ph = pool.photos[b]
        comp = pool.comp[ph]
        rel = (np.clip(comp[:, 0] + comp[:, 1] + 0.5 * comp[:, 3], 0, 1), comp[:, 3])
        for j in range(2):
            keep = rel[j] > 1 - ta
            for k in range(3):
                p = pool.exc[ph, k]
                sel = keep & ((p > 1 - tb) | (p < tb))
                q = p[sel] if sel.any() else p
                hi = q >= 0.5
                none_hi = np.prod(1 - q[hi])
                P = 1 - none_hi + none_hi * q[~hi].sum() / len(q)
                P = float(np.clip(P, 0.0001, 1 - 0.0001))
                out[i, j, k] = np.log(P / (1 - P))
    return out

def event_center(z, ev):
    out = z.copy()
    for e in set(ev):
        out[ev == e] -= z[ev == e].mean(0)
    return out

def anchor_variant(pool, t, cfg, mode):
    c = dict(pool.cfg)
    if mode == 'nogate':
        pool.cfg = dict(c, rel='none')
    elif mode == 'mean':
        pool.cfg = dict(c, q=0.5)
    (_, z) = pool.table(t)
    pool.cfg = c
    return z

def fused(pool, t, zA, tr, te, cfg, seed, centered=True, anchor='full'):
    st = cfg['branch']
    scfg = dict(cfg, **cfg.get('branch_cfg', {}))
    (name, transfer) = (st[:-2], True) if st.endswith('_t') else (st, False)
    zM = train_mil(name, pool, t, zA, tr, te, scfg, seed, transfer)
    if centered:
        zM = event_center(zM, t.event.values[te])
    za = zA if anchor == 'full' else anchor_variant(pool, t, cfg, anchor)
    return za[te] + cfg['lam'] * zM

def run_model(m, pool, t, zA, tr, te, cfg, seed):
    if m == 'hct':
        return fused(pool, t, zA, tr, te, cfg, seed)
    if m == 'hct_raw':
        return fused(pool, t, zA, tr, te, cfg, seed, centered=False)
    if m == 'hct_nogate':
        return fused(pool, t, zA, tr, te, cfg, seed, anchor='nogate')
    if m == 'hct_mean':
        return fused(pool, t, zA, tr, te, cfg, seed, anchor='mean')
    if m == 'hct_transfer':
        return zA[te]
    if m == 'liu_fusion':
        return bayes_fusion(pool, t, cfg)[te]
    if m.startswith('probe_'):
        return image_level(pool, t, m.split('_')[1])[te]
    if m.startswith('cnn_'):
        (_, arch, rule) = m.split('_')
        lv = np.load(ROOT / 'results' / 'phinet_cnn' / f'{arch}_photo_level_probs.npy', mmap_mode='r')
        return image_level(pool, t, rule, np.asarray(lv[seed % len(lv)], np.float32))[te]
    (name, transfer) = (m[:-2], True) if m.endswith('_t') else (m, False)
    return train_mil(name, pool, t, zA, tr, te, cfg, seed, transfer)

def to_frame(t, rows, z, m):
    p = 1 / (1 + np.exp(-np.sort(z, -1)[..., ::-1]))
    d = {'building_id': t.building_id.values[rows], 'event': t.event.values[rows], 'model': m}
    for (j, f) in enumerate(hd.FIELDS):
        c = np.concatenate([np.ones((len(rows), 1)), p[:, j], np.zeros((len(rows), 1))], 1)
        for k in range(4):
            d[f'{f}_p{k}'] = c[:, k] - c[:, k + 1]
    return pd.DataFrame(d)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--cfg', default='{}')
    ap.add_argument('--events', default=','.join(hd.EVENTS))
    a = ap.parse_args()
    cfg = dict(CFG, **json.loads(a.cfg))
    out = ROOT / 'results' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / 'cfg.json').write_text(json.dumps(cfg, indent=1))
    pool = Pool(cfg)
    (dev, zdev) = pool.table(hd.dev_buildings())
    test_events = a.events.split(',')
    for m in a.models.split(','):
        seeds = 1 if m in ('hct_transfer', 'liu_fusion') or m.startswith('probe_') else a.seeds
        if m.startswith('cnn_'):
            seeds = len(np.load(ROOT / 'results' / 'phinet_cnn' / f"{m.split('_')[1]}_photo_level_probs.npy", mmap_mode='r'))
        frames = []
        for e in test_events:
            tr = np.where((dev.event != e).values)[0]
            te = np.where((dev.event == e).values)[0]
            Zs = [run_model(m, pool, dev, zdev, tr, te, cfg, s) for s in range(seeds)]
            frames.append((dev, te, np.stack(Zs)))
        mean = pd.concat([to_frame(t, te, Z.mean(0), m) for (t, te, Z) in frames], ignore_index=True)
        mean.to_parquet(out / f'pred_{m}.parquet')
        per = [pd.concat([to_frame(t, te, Z[s], m) for (t, te, Z) in frames], ignore_index=True) for s in range(seeds)]
        truth = pd.concat([t.iloc[te] for (t, te, _) in frames], ignore_index=True)
        s_mean = score(mean, truth)
        s_seed = [score(p, truth) for p in per]
        spread = {f: {k: dict(mean=float(np.mean([s[f][k] for s in s_seed])), sd=float(np.std([s[f][k] for s in s_seed]))) for k in s_mean[f] if isinstance(s_mean[f][k], float)} for f in hd.FIELDS if f in s_mean}
        (out / f'score_{m}.json').write_text(json.dumps(dict(s_mean, spread=spread), indent=1))
if __name__ == '__main__':
    main()
