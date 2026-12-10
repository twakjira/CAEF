import glob
import hashlib
import pathlib
import numpy as np
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]
FEAT = ROOT / 'data' / 'features'

def main():
    recs = []
    for f in sorted(glob.glob(str(ROOT / 'data' / 'raw' / '**' / 'task*_X_*.npy'), recursive=True)):
        (task, _, split) = pathlib.Path(f).stem.split('_')
        X = np.load(f, mmap_mode='r')
        y = np.load(glob.glob(str(ROOT / 'data' / 'raw' / '**' / f'{task}_y_{split}.npy'), recursive=True)[0]).argmax(1)
        for j in range(len(X)):
            h = hashlib.md5(np.ascontiguousarray(X[j]).astype(np.float16).tobytes()).hexdigest()
            recs.append((h, task, split, j, int(y[j])))
    R = pd.DataFrame(recs, columns=['hash', 'task', 'split', 'idx', 'y'])
    R.to_parquet(ROOT / 'data' / 'phinet_index.parquet')
if __name__ == '__main__':
    main()
