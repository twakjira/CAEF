import itertools
import json
import os
import pathlib
import sys
import numpy as np
from joblib import Parallel, delayed
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd
from hct.probes import apply_probes, fit_probes
OUT = ROOT / 'results' / 'transfer' / 'folds'
L = ROOT / 'results' / 'leakage'
EVENTS = list(hd.EVENTS)

def key(events):
    return '__'.join(sorted(events))

def run(events, audit, attributed, X):
    os.environ['OMP_NUM_THREADS'] = '4'
    excl = set(audit).union(*(attributed[e] for e in events))
    P = fit_probes(sorted(excl), tasks=('level', 'component'))
    o = apply_probes(P, X)
    np.savez(OUT / f'{key(events)}.npz', exceed=o['exceed'].astype(np.float32), level=o['level'].astype(np.float32), component=o['component'].astype(np.float32))
    return (key(events), dict(P['acc'], n_excluded=len(excl)))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((L / 'exclude_hashes.json').read_text())
    attributed = {e: set(v) for (e, v) in json.loads((L / 'event_exclusion.json').read_text())['hashes'].items()}
    (_, D, S) = hd.load_views()
    X = np.concatenate([np.asarray(D[:, 0], np.float32), np.asarray(S[:, 0], np.float32)], 1)
    jobs = [(e,) for e in EVENTS] + list(itertools.combinations(EVENTS, 2))
    res = Parallel(n_jobs=14)((delayed(run)(ev, audit, attributed, X) for ev in jobs))
    (OUT / 'acc.json').write_text(json.dumps(dict(res), indent=1))
if __name__ == '__main__':
    main()
