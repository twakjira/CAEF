import copy
import json
import pathlib
import sys
import numpy as np
from sklearn.metrics import cohen_kappa_score
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'scripts'))
from hct import data as hd
from hct.metrics import score
from run_hct import CFG, Pool, bayes_fusion, event_center, image_level, to_frame, train_mil
OUT = ROOT / 'results' / 'nested'
QS = (0.6, 0.7, 0.75, 0.8, 0.9)
LAMS = (0.25, 0.5, 0.75, 1.0)
GRID = [dict(d=128, epochs=15), dict(d=128, epochs=40), dict(d=256, epochs=15), dict(d=256, epochs=40)]
LIU = [(0.3, 0.3), (0.3, 0.5), (0.5, 0.3), (0.5, 0.5)]
MIL = ['meanpool', 'maxpool', 'abmil', 'clam', 'dsmil', 'transmil']
MILS = MIL + [m + '_t' for m in MIL]
IMAGE = ('probe', 'cnn_resnet50', 'cnn_vitb16')
RULES = ('mean', 'max', 'vote')
BASE = dict(CFG, view='whole', probe='both', rel='none', lr=0.0003, drop=0.1)
EVENTS = list(hd.EVENTS)
SEEDS = 5

def setup(q):
    pool = Pool(dict(BASE, q=q))
    (t, zA) = pool.table(hd.dev_buildings())
    return (pool, t, zA)

def anchored(pool, t, q):
    pool.cfg = dict(pool.cfg, q=q)
    return pool.table(t)[1]

def fold_pool(pool, events, cache={}):
    k = '__'.join(sorted(events))
    if k not in cache:
        F = np.load(ROOT / 'results' / 'transfer' / 'folds' / f'{k}.npz')
        p = copy.copy(pool)
        p.cfg = dict(pool.cfg)
        (p.exc, p.comp) = (F['exceed'], F['component'])
        p.T = pool.T.copy()
        (p.T[:, 0:3], p.T[:, 3:7], p.T[:, 7:11]) = (F['exceed'], F['level'], F['component'])
        cache[k] = p
    return cache[k]

def center(t, rows, z):
    return event_center(z, t.event.values[rows])

def image_seeds(pool, t, c, rule):
    if c == 'probe':
        return np.stack([image_level(pool, t, rule)[:, 0]])
    lv = np.load(ROOT / 'results' / 'phinet_cnn' / f'{c[4:]}_photo_level_probs.npy', mmap_mode='r')
    return np.stack([image_level(pool, t, rule, np.asarray(lv[s], np.float32))[:, 0] for s in range(len(lv))])

def rows_of(t, events):
    return np.where(t.event.isin(events).values)[0]

def qwk3(t, rows, z):
    y = t.dmg_rc.values[rows]
    ok = np.isfinite(y)
    g = (np.sort(z, -1) > 0).sum(-1)
    return float(cohen_kappa_score(y[ok].astype(int), g[ok], weights='quadratic'))

def inner_loeo(fn, t, U):
    (rows, zs) = ([], [])
    for f in U:
        tr = rows_of(t, [x for x in U if x != f])
        te = rows_of(t, [f])
        rows.append(te)
        zs.append(fn(tr, te))
    return (np.concatenate(rows), np.concatenate(zs))

def stage_anchor():
    (pool, t, _) = setup(0.7)
    res = {}
    for e in EVENTS:
        rows = rows_of(t, [x for x in EVENTS if x != e])
        sc = {str(q): qwk3(t, rows, anchored(pool, t, q)[rows, 0]) for q in QS}
        res[e] = dict(q=float(max(sc, key=sc.get)), scores=sc)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'anchor.json').write_text(json.dumps(res, indent=1))

def stage_inner(e, k):
    U = [x for x in EVENTS if x != e]
    q = json.loads((OUT / 'anchor.json').read_text())[e]['q']
    (pool, t, zA) = setup(q)
    d = OUT / 'inner' / e
    d.mkdir(parents=True, exist_ok=True)
    cfg = dict(BASE, **GRID[k])
    for m in MILS:
        f = d / f'{m}_c{k}.npz'
        if f.exists():
            continue
        (name, tf) = (m[:-2], True) if m.endswith('_t') else (m, False)
        (rows, z) = inner_loeo(lambda tr, te: train_mil(name, pool, t, zA, tr, te, cfg, 0, tf)[:, 0], t, U)
        np.savez(f, rows=rows, z=z)

def stage_select():
    (pool, t, _) = setup(0.7)
    anchor = json.loads((OUT / 'anchor.json').read_text())
    sel = dict(anchor={e: v['q'] for (e, v) in anchor.items()}, folds={})
    img = {(c, r): image_seeds(pool, t, c, r).mean(0) for c in IMAGE for r in RULES}
    for e in EVENTS:
        U = [x for x in EVENTS if x != e]
        d = OUT / 'inner' / e
        zA = anchored(pool, t, anchor[e]['q'])
        s = {}
        for m in MILS:
            sc = {}
            for k in range(len(GRID)):
                r = np.load(d / f'{m}_c{k}.npz')
                sc[str(k)] = qwk3(t, r['rows'], r['z'])
            s[m] = dict(k=int(max(sc, key=sc.get)), scores=sc)
        rows = rows_of(t, U)
        sc = {f'{ta}_{tb}': qwk3(t, rows, bayes_fusion(pool, t, dict(BASE, ta=ta, tb=tb))[rows, 0]) for (ta, tb) in LIU}
        s['liu_fusion'] = dict(k=max(sc, key=sc.get), scores=sc)
        for c in IMAGE:
            sc = {r: qwk3(t, rows, img[c, r][rows]) for r in RULES}
            s[f'image_{c}'] = dict(rule=max(sc, key=sc.get), scores=sc)
        for m in MIL:
            v = {}
            for k in range(len(GRID)):
                r = np.load(d / f'{m}_c{k}.npz')
                mc = center(t, r['rows'], r['z'])
                for lam in LAMS:
                    v[f'{k}_{lam}'] = qwk3(t, r['rows'], zA[r['rows'], 0] + lam * mc)
            b = max(v, key=v.get)
            s[f'branch_{m}'] = dict(k=int(b.split('_')[0]), lam=float(b.split('_')[1]), best=v[b], scores=v)
        s['anchored_inner'] = qwk3(t, rows, zA[rows, 0])
        cands = {m: s[f'branch_{m}']['best'] for m in MIL}
        s['branch_choice'] = max(cands, key=cands.get)
        sel['folds'][e] = s
    (OUT / 'selected.json').write_text(json.dumps(sel, indent=1))

def save(d, m, rows, Z):
    np.savez(d / f'{m}.npz', rows=rows, Z=np.asarray(Z, np.float32))

def stage_final(e, part):
    sel = json.loads((OUT / 'selected.json').read_text())
    (s, q) = (sel['folds'][e], sel['anchor'][e])
    (pool, t, zA) = setup(q)
    U = [x for x in EVENTS if x != e]
    (tr, te) = (rows_of(t, U), rows_of(t, [e]))
    d = OUT / 'final_folds' / e
    d.mkdir(parents=True, exist_ok=True)
    if part == 'mil':
        for m in MILS:
            if (d / f'{m}.npz').exists():
                continue
            (name, tf) = (m[:-2], True) if m.endswith('_t') else (m, False)
            cfg = dict(BASE, **GRID[s[m]['k']])
            save(d, m, te, [train_mil(name, pool, t, zA, tr, te, cfg, sd, tf)[:, 0] for sd in range(SEEDS)])
        return
    (ta, tb) = (float(x) for x in s['liu_fusion']['k'].split('_'))
    pe = fold_pool(pool, (e,))
    save(d, 'liu_fusion', te, [bayes_fusion(pe, t, dict(BASE, ta=ta, tb=tb))[te, 0]])
    stage_image(e)
    save(d, 'hct_transfer', te, [anchored(pe, t, q)[te, 0]])
    stage_branch(e)

def stage_image(e):
    s = json.loads((OUT / 'selected.json').read_text())['folds'][e]
    (pool, t, _) = setup(0.7)
    te = rows_of(t, [e])
    for c in IMAGE:
        p = fold_pool(pool, (e,)) if c == 'probe' else pool
        save(OUT / 'final_folds' / e, c, te, image_seeds(p, t, c, s[f'image_{c}']['rule'])[:, te])

def stage_branch(e):
    sel = json.loads((OUT / 'selected.json').read_text())
    (s, q) = (sel['folds'][e], sel['anchor'][e])
    st = s['branch_choice']
    c = s[f'branch_{st}']
    (pool, t, zA) = setup(q)
    U = [x for x in EVENTS if x != e]
    (tr, te) = (rows_of(t, U), rows_of(t, [e]))
    d = OUT / 'final_folds' / e
    old = d / 'branch.npz'
    prev = np.load(old) if old.exists() else None
    reuse = prev is not None and str(prev['st']) == st and (int(prev['k']) == c['k']) and np.array_equal(prev['rows'], te)
    if reuse:
        M = list(prev['M'])
    else:
        cfg = dict(BASE, **GRID[c['k']])
        M = [train_mil(st, pool, t, zA, tr, te, cfg, sd, False)[:, 0] for sd in range(SEEDS)]
    lam = c['lam']
    pe = fold_pool(pool, (e,))
    (za, zmed) = (anchored(pe, t, q), anchored(pe, t, 0.5))
    save(d, 'hct', te, [za[te, 0] + lam * center(t, te, m) for m in M])
    save(d, 'hct_raw', te, [za[te, 0] + lam * m for m in M])
    save(d, 'hct_mean', te, [zmed[te, 0] + lam * center(t, te, m) for m in M])
    save(d, 'hct_noanchor', te, list(M))
    np.savez(d / 'branch.npz', rows=te, M=np.asarray(M, np.float32), st=np.array(st), k=np.array(c['k']))

def stage_merge():
    (pool, t, _) = setup(0.7)
    out = OUT / 'final'
    out.mkdir(parents=True, exist_ok=True)
    names = sorted({p.stem for p in (OUT / 'final_folds' / EVENTS[0]).glob('*.npz')} - {'branch'})
    for m in names:
        parts = [np.load(OUT / 'final_folds' / e / f'{m}.npz') for e in EVENTS]
        rows = np.concatenate([p['rows'] for p in parts])
        Z = np.concatenate([p['Z'] for p in parts], 1)
        two = lambda z: np.stack([z, z], 1)
        mean = to_frame(t, rows, two(Z.mean(0)), m)
        per = [to_frame(t, rows, two(Z[i]), m) for i in range(len(Z))]
        truth = t.iloc[rows].reset_index(drop=True)
        s_mean = score(mean, truth)
        s_seed = [score(p, truth) for p in per]
        spread = {'dmg_rc': {k: dict(mean=float(np.mean([x['dmg_rc'][k] for x in s_seed])), sd=float(np.std([x['dmg_rc'][k] for x in s_seed]))) for k in s_mean['dmg_rc'] if isinstance(s_mean['dmg_rc'][k], float)}}
        mean.to_parquet(out / f'pred_{m}.parquet')
        (out / f'score_{m}.json').write_text(json.dumps(dict(dmg_rc=s_mean['dmg_rc'], spread=spread), indent=1))
if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'anchor':
        stage_anchor()
    elif st == 'inner':
        stage_inner(sys.argv[2], int(sys.argv[3]))
    elif st == 'select':
        stage_select()
    elif st == 'final':
        stage_final(sys.argv[2], sys.argv[3])
    elif st == 'branch':
        stage_branch(sys.argv[2])
    elif st == 'image':
        for e in EVENTS:
            stage_image(e)
    elif st == 'merge':
        stage_merge()
