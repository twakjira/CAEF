import pathlib
import numpy as np
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]
LEVEL_MAP = np.array([3, 1, 2, 0])

def phinet_table(exclude=()):
    R = pd.read_parquet(ROOT / 'data' / 'phinet_index.parquet')
    feats = {}
    for ((task, split), g) in R.groupby(['task', 'split']):
        f = ROOT / 'data' / 'features' / f'{task}_{split}.npz'
        if f.exists():
            f = np.load(f)
            feats[task, split] = (f['dino'], f['sig'])
    avail = R[[(t, s) in feats for (t, s) in zip(R.task, R.split)]]
    R = R[R.hash.isin(set(avail.hash))]
    first = avail.drop_duplicates('hash').reset_index(drop=True)
    X = np.zeros((len(first), 3200), np.float32)
    for ((task, split), g) in first.groupby(['task', 'split']):
        (d, s) = feats[task, split]
        X[g.index.values, :2048] = d[g.idx.values]
        X[g.index.values, 2048:] = s[g.idx.values]
    pos = pd.Series(np.arange(len(first)), index=first.hash)
    Y = np.full((len(first), 8), -1, np.int64)
    for (t, g) in R.groupby('task'):
        y = g.y.values if t != 'task7' else LEVEL_MAP[g.y.values]
        Y[pos[g.hash].values, int(t[-1]) - 1] = y
    split = R.groupby('hash').split.agg(lambda s: 'test' if 'test' in set(s) else 'train')
    sp = split[first.hash].values
    keep = ~first.hash.isin(set(exclude)).values | (sp == 'test')
    return (first.hash.values[keep], X[keep], Y[keep], sp[keep])
