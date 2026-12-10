import os
import pathlib
import numpy as np
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]
RECON = pathlib.Path(os.environ.get('CAEF_SURVEY_ROOT', 'survey_data'))
VIEWS = ROOT / 'data' / 'recon_views'
EVENTS = ['Bingol2003', 'Duzce1999', 'Haiti2010', 'Pisco2007', 'Nepal2015', 'Ecuador2016', 'Taiwan2016']
FIELDS = ['dmg_rc', 'dmg_mas']
DOC_MAX = 0.3
ROLE_NAMES = ['facade', 'column', 'wall', 'interior', 'damage', 'joint', 'beam', 'slab', 'rcwall', 'collapse', 'document', 'other']

def _roles():
    R = np.load(ROOT / 'model' / 'photo_roles.npz')
    (protos, scale) = (R['protos'], float(R['scale']))

    def probs(s):
        z = scale * (np.asarray(s, np.float32) @ protos.T)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    return (ROLE_NAMES, probs)

def photos():
    return pd.read_csv(ROOT / 'data' / 'photos.csv')

def load_views():
    return (pd.read_parquet(VIEWS / 'index.parquet'), np.load(VIEWS / 'dino224.npy', mmap_mode='r'), np.load(VIEWS / 'siglip384.npy', mmap_mode='r'))

def photo_mask(idx, S):
    (names, rp) = _roles()
    ok = idx.ok.values == 1
    keep = ok & (rp(S[:, 0])[:, names.index('document')] < DOC_MAX)
    P = photos()
    P = P[P.used.notna()]
    used = dict(zip(P.path, P.used.astype(bool)))
    listed = idx.path.isin(used).values
    keep[listed] = idx.path[listed].map(used).values.astype(bool) & ok[listed]
    return keep

def dev_buildings():
    return pd.read_csv(ROOT / 'data' / 'buildings.csv')
