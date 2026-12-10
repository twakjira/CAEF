import argparse
import json
import pathlib
import sys
import numpy as np
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd

def qwk_fast(y, g, K=4):
    O = np.zeros((K, K))
    np.add.at(O, (y, g), 1)
    W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-12)

def qwk_event(y, g, ev):
    return float(np.mean([qwk_fast(y[ev == e], g[ev == e]) for e in np.unique(ev)]))

def grades(P, f):
    p = P[[f'{f}_p{k}' for k in range(4)]].values
    return (np.cumsum(p, 1) < 0.5).sum(1)

def rps(P, f, b, y):
    p = P.set_index('building_id').loc[b, [f'{f}_p{k}' for k in range(4)]].values
    e = np.stack([p[:, k:].sum(1) for k in (1, 2, 3)], 1)
    return ((e - np.stack([y >= k for k in (1, 2, 3)], 1)) ** 2).mean(1)

def rps_rows(ours, preds, f, b, y, idx, ablation):
    ro = rps(ours, f, b, y)
    so = np.array([ro[i].mean() for i in idx])
    rows = {}
    for (m, P) in preds.items():
        rb = rps(P, f, b, y)
        sb = np.array([rb[i].mean() for i in idx])
        (den, den0) = (so, ro.mean()) if ablation else (sb, rb.mean())
        pct = 100 * (sb - so) / den
        rows[m] = dict(rps_ours=float(ro.mean()), rps_base=float(rb.mean()), pct=float(100 * (rb.mean() - ro.mean()) / den0), pct_ci=[float(np.quantile(pct, 0.025)), float(np.quantile(pct, 0.975))], p_boot=float(((sb - so <= 0).sum() + 1) / (len(idx) + 1)), n=len(b))
    return rows

def holm(p):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for (r, i) in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--ours', default='hct')
    ap.add_argument('--truth', default='dev')
    ap.add_argument('--B', type=int, default=10000)
    ap.add_argument('--family', default='baselines')
    ap.add_argument('--fields', default=','.join(hd.FIELDS))
    ap.add_argument('--metric', default='qwk')
    a = ap.parse_args()
    d = ROOT / 'results' / a.tag
    truth = hd.dev_buildings().set_index('building_id')
    preds = {f.stem[5:]: pd.read_parquet(f) for f in sorted(d.glob('pred_*.parquet'))}
    ours = preds.pop(a.ours)
    preds = {m: P for (m, P) in preds.items() if m.startswith('hct_') == (a.family == 'ablations')}
    rng = np.random.default_rng(0)
    out = {}
    for f in a.fields.split(','):
        common = set(ours.building_id)
        for P in preds.values():
            common &= set(P.building_id)
        b = sorted((x for x in common if np.isfinite(truth.loc[x, f])))
        if len(b) < 30:
            continue
        y = truth.loc[b, f].values.astype(int)
        ev = truth.loc[b, 'event'].values
        go = grades(ours.set_index('building_id').loc[b], f)
        strata = [np.where(ev == e)[0] for e in sorted(set(ev))]
        idx = [np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata]) for _ in range(a.B)]
        base_o = qwk_fast(y, go)
        rows = {}
        if a.metric == 'qwk_event':
            ko = np.array([qwk_event(y[i], go[i], ev[i]) for i in idx])
            for (m, P) in preds.items():
                gb = grades(P.set_index('building_id').loc[b], f)
                kb = np.array([qwk_event(y[i], gb[i], ev[i]) for i in idx])
                delta = ko - kb
                rows[m] = dict(ours=qwk_event(y, go, ev), base=qwk_event(y, gb, ev), delta=float(qwk_event(y, go, ev) - qwk_event(y, gb, ev)), ci=[float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))], p_boot=float(((delta <= 0).sum() + 1) / (len(delta) + 1)), n=len(b))
            adj = holm(np.array([r['p_boot'] for r in rows.values()]))
            for ((m, r), p) in zip(rows.items(), adj):
                r['p_holm'] = float(p)
            out[f] = rows
            continue
        if a.metric == 'rps':
            rows = rps_rows(ours, preds, f, b, y, idx, a.family == 'ablations')
            adj = holm(np.array([r['p_boot'] for r in rows.values()]))
            for ((m, r), p) in zip(rows.items(), adj):
                r['p_holm'] = float(p)
            out[f] = rows
            continue
        for (m, P) in preds.items():
            gb = grades(P.set_index('building_id').loc[b], f)
            ko = np.array([qwk_fast(y[i], go[i]) for i in idx])
            kb = np.array([qwk_fast(y[i], gb[i]) for i in idx])
            delta = ko - kb
            pct = 100 * delta / (1 - (ko if a.family == 'ablations' else kb))
            (k_o, k_b) = (base_o, qwk_fast(y, gb))
            pct0 = 100 * (k_o - k_b) / (1 - (k_o if a.family == 'ablations' else k_b))
            rows[m] = dict(qwk_ours=float(base_o), qwk_base=float(qwk_fast(y, gb)), delta=float(base_o - qwk_fast(y, gb)), ci=[float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))], pct=float(pct0), pct_ci=[float(np.quantile(pct, 0.025)), float(np.quantile(pct, 0.975))], p_boot=float(((delta <= 0).sum() + 1) / (len(delta) + 1)), n=len(b))
        adj = holm(np.array([r['p_boot'] for r in rows.values()]))
        for ((m, r), p) in zip(rows.items(), adj):
            r['p_holm'] = float(p)
        out[f] = rows
    suffix = '' if a.metric == 'qwk' else f'_{a.metric}'
    (d / f'compare_{a.ours}_{a.family}{suffix}.json').write_text(json.dumps(out, indent=1))
if __name__ == '__main__':
    main()
