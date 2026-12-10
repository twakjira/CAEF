import json
import pathlib
import pickle
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd
from hct.probes import apply_probes, fit_probes
OUT = ROOT / 'results' / 'transfer'
KEYS = ('exceed', 'level', 'component', 'scene', 'spall', 'collapse', 'state')

def main():
    feats = sys.argv[1] if len(sys.argv) > 1 else 'both'
    sfx = '' if feats == 'both' else f'_{feats}'
    OUT.mkdir(parents=True, exist_ok=True)
    excl = json.loads((ROOT / 'results' / 'leakage' / 'exclude_hashes.json').read_text())
    if (OUT / f'probes{sfx}.pkl').exists():
        P = pickle.load(open(OUT / f'probes{sfx}.pkl', 'rb'))
    else:
        P = fit_probes(excl, feats=feats)
        (OUT / f'probe_acc{sfx}.json').write_text(json.dumps(dict(P['acc'], n_excluded=len(excl)), indent=1))
        pickle.dump(P, open(OUT / f'probes{sfx}.pkl', 'wb'))
    (idx, D, S) = hd.load_views()
    (n, v) = D.shape[:2]
    res = {k: [] for k in KEYS}
    for k in range(0, n, 4096):
        X = np.concatenate([np.asarray(D[k:k + 4096], np.float32), np.asarray(S[k:k + 4096], np.float32)], 2)
        o = apply_probes(P, X.reshape(-1, X.shape[-1]))
        o['component'] = o.pop('component')
        for key in KEYS:
            res[key].append(o[key].reshape(len(X), v, -1).astype(np.float32))
    np.savez(OUT / f'photo_outputs{sfx}.npz', **{k: np.concatenate(x) for (k, x) in res.items()})
if __name__ == '__main__':
    main()
