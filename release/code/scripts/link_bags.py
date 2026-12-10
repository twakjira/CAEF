import os
import pathlib
import sys
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]

def main():
    downloads = pathlib.Path(sys.argv[1]).resolve()
    survey_root = pathlib.Path(os.environ.get('CAEF_SURVEY_ROOT', 'survey_data')).resolve()
    need = sorted({p.split('/')[2] for p in pd.read_csv(ROOT / 'data' / 'photos.csv').path})
    (survey_root / 'data' / 'bags').mkdir(parents=True, exist_ok=True)
    for name in need:
        target = survey_root / 'data' / 'bags' / name
        if target.exists():
            continue
        found = sorted(downloads.glob(name.split('_bag_')[0] + '_bag_*'))
        if not found:
            continue
        target.symlink_to(found[-1], target_is_directory=True)
if __name__ == '__main__':
    main()
