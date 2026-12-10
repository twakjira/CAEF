import numpy as np
from sklearn.metrics import cohen_kappa_score
from .data import FIELDS

def _grade(P, f):
    p = P[[f'{f}_p{k}' for k in range(4)]].values
    return ((np.cumsum(p, 1) < 0.5).sum(1), p)

def score(P, truth):
    T = truth.set_index('building_id')
    res = {}
    for f in FIELDS:
        y = T.loc[P.building_id, f].values
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        (g, p) = _grade(P, f)
        (y, g, p, ev) = (y[ok].astype(int), g[ok], p[ok], P.event.values[ok])
        per = {}
        for e in sorted(set(ev)):
            m = ev == e
            if m.sum() >= 10 and len(set(y[m])) > 1:
                per[e] = float(cohen_kappa_score(y[m], g[m], weights='quadratic'))
        res[f] = dict(qwk=float(cohen_kappa_score(y, g, weights='quadratic')), acc=float((y == g).mean()), qwk_event_mean=float(np.mean(list(per.values()))) if per else float('nan'), n=int(ok.sum()), per_event=per)
    return res
