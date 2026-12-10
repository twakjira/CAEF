import json
import pathlib
import sys
import numpy as np
import torch
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'scripts'))
from hct import data as hd
from hct.baselines import REGISTRY, aux_loss
from hct.model import ordinal_loss
from nested import BASE
from run_hct import Pool, bag
MODEL = ROOT / 'model'

def main():
    cfg_model = json.loads((MODEL / 'config.json').read_text())
    cfg = dict(BASE, d=cfg_model['width'], epochs=cfg_model['epochs'], drop=cfg_model['dropout'])
    pool = Pool(dict(BASE, q=cfg_model['quantile_level']))
    (t, _) = pool.table(hd.dev_buildings())
    tr = np.arange(len(t))
    ph = np.concatenate([pool.photos[b] for b in t.building_id[tr]])
    (mu, sd) = (pool.X[ph].mean(0), pool.X[ph].std(0) + 1e-06)
    np.savez(MODEL / 'mil_norm.npz', mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    feats = torch.cat([torch.from_numpy(((pool.X - mu) / sd).astype(np.float32)).cuda(), torch.zeros(1, pool.X.shape[1], device='cuda')])
    Y = torch.tensor(t[hd.FIELDS].values, dtype=torch.float32).cuda()
    for seed in range(cfg_model['seeds']):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = REGISTRY[cfg_model['mil_model']](feats.shape[1], d=cfg['d'], drop=cfg['drop'], n_z=0).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
        for ep in range(cfg['epochs']):
            net.train()
            perm = rng.permutation(tr)
            for k in range(0, len(perm), cfg['bs']):
                rows = perm[k:k + cfg['bs']]
                (X, M) = bag(pool, t, rows, cfg['max_photos'], rng, feats)
                loss = ordinal_loss(net(X, M, None)[:, 0], Y[rows, 0]) + aux_loss(net, Y[rows])
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save({k: v.cpu() for (k, v) in net.state_dict().items()}, MODEL / f'mil_seed{seed}.pt')
if __name__ == '__main__':
    main()
