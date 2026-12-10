import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from .component import phinet_table
TASKS = {'scene': 0, 'state': 1, 'spall': 2, 'collapse': 4, 'component': 5, 'level': 6}
COLS = {'both': slice(0, 3200), 'sig': slice(2048, 3200)}

def fit_probes(exclude=(), grid=(0.001, 0.003, 0.01, 0.03), seed=0, feats='both', tasks=TASKS):
    (h, X, Y, sp) = phinet_table(exclude)
    X = np.ascontiguousarray(X[:, COLS[feats]])
    tr = sp == 'train'
    (mu, sd) = (X[tr].mean(0), X[tr].std(0) + 1e-06)
    Z = (X - mu) / sd
    (models, acc) = ({}, {})
    for name in tasks:
        j = TASKS[name]
        m = tr & (Y[:, j] >= 0)
        te = (sp == 'test') & (Y[:, j] >= 0)
        sc = {c: cross_val_score(LogisticRegression(C=c, max_iter=3000), Z[m], Y[m, j], cv=3).mean() for c in grid}
        c = max(sc, key=sc.get)
        clf = LogisticRegression(C=c, max_iter=5000, random_state=seed).fit(Z[m], Y[m, j])
        models[name] = clf
        acc[name] = dict(C=c, test_acc=float((clf.predict(Z[te]) == Y[te, j]).mean()), n_train=int(m.sum()), n_test=int(te.sum()))
    return dict(models=models, mu=mu, sd=sd, acc=acc, feats=feats)

def apply_probes(P, X):
    Z = (np.asarray(X, np.float32)[:, COLS[P.get('feats', 'both')]] - P['mu']) / P['sd']
    out = {name: clf.predict_proba(Z) for (name, clf) in P['models'].items()}
    if 'level' in out:
        lv = out['level']
        out['exceed'] = np.stack([lv[:, k:].sum(1) for k in (1, 2, 3)], 1)
    return out
