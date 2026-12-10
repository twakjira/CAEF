# Reproducing the results

The scripts in `release/code/scripts` reproduce the evaluation of CAEF from the public data. Every command below is run
from `release/code` with the environment of [Installation](installation.md). The predictions of CAEF and the overlap
audit results in [Downloads](data.md#downloads) allow the main results to be checked without a rerun.

## 1. Download the data

| Data | Source | Folder |
|---|---|---|
| Düzce 1999, Bingöl 2003, Pisco 2007, and Haiti 2010 surveys | [DataCenterHub 454](https://doi.org/10.7277/ACX0-DG18) | `$CAEF_SURVEY_ROOT/data/bags/454_bag_*` |
| Gorkha 2015 survey | [DataCenterHub 537](https://doi.org/10.7277/Z82F-0728) | `$CAEF_SURVEY_ROOT/data/bags/537_bag_*` |
| Ecuador 2016 survey | [DataCenterHub 535](https://doi.org/10.7277/ZFK0-Q384) | `$CAEF_SURVEY_ROOT/data/bags/535_bag_*` |
| Meinong 2016 survey | [DataCenterHub 534](https://doi.org/10.7277/P1TB-XC21) | `$CAEF_SURVEY_ROOT/data/bags/534_bag_*` |
| PEER Hub ImageNet tasks 1 to 8 | [PEER Hub ImageNet](https://apps.peer.berkeley.edu/phi-net/) | `release/data/raw` |

Each DataCenterHub survey is downloaded as a BagIt archive from its dataset page and extracted. The photograph list in
`release/data/photos.csv` refers to the bag folder names of the downloads used in this study. The helper script links the
extracted bags under the expected names, whatever their download date.

```bash
export CAEF_SURVEY_ROOT=/path/to/survey_data
python scripts/link_bags.py /path/to/extracted_bags
```

PEER Hub ImageNet is placed as the released NumPy files, for instance `task7_X_train.npy` and `task7_y_train.npy`, anywhere
below `release/data/raw`.

## 2. Features

```bash
python scripts/merge_phinet.py
python scripts/probe_features.py
python scripts/extract_views.py
```

`merge_phinet.py` merges identical PEER Hub ImageNet images across tasks, `probe_features.py` encodes the PEER Hub ImageNet
images, and `extract_views.py` encodes the 27,553 reconnaissance photographs (whole photograph with four quadrants).

## 3. Excluded PEER Hub ImageNet images

```bash
mkdir -p ../results/leakage
cp ../audit/exclude_hashes.json ../audit/event_exclusion.json ../results/leakage/
```

The overlap audit removed 55 PEER Hub ImageNet images from training (`exclude_hashes.json`). The file `event_exclusion.json`
lists the PEER Hub ImageNet images attributed to each of the seven earthquakes, excluded when that earthquake is withheld.

## 4. Component classifiers and image-level baselines

```bash
python scripts/fit_transfer.py
python scripts/fit_transfer_folds.py
python scripts/run_phinet_cnn.py --arch resnet50
python scripts/run_phinet_cnn.py --arch vitb16
```

`fit_transfer.py` trains the six component classifiers on all audited images, and `fit_transfer_folds.py` trains the damage
level classifiers without the images attributed to each test earthquake. `run_phinet_cnn.py` fine tunes the ResNet-50 and
ViT-B/16 baselines on PEER Hub ImageNet.

## 5. Nested leave-one-earthquake-out evaluation

```bash
python scripts/nested.py anchor
for e in Duzce1999 Bingol2003 Pisco2007 Haiti2010 Nepal2015 Ecuador2016 Taiwan2016; do
  for k in 0 1 2 3; do python scripts/nested.py inner $e $k; done
done
python scripts/nested.py select
for e in Duzce1999 Bingol2003 Pisco2007 Haiti2010 Nepal2015 Ecuador2016 Taiwan2016; do
  python scripts/nested.py final $e mil
  python scripts/nested.py final $e caef
done
python scripts/nested.py merge
```

`anchor` selects the quantile level of each fold, `inner` trains the MIL models of one grid configuration in the inner
cross-validation, `select` chooses the settings of every model, `final` trains the selected models with five seeds, and
`merge` writes the predictions with the scores to `results/nested/final`.
The inner search of one test earthquake took about one hour on an NVIDIA RTX PRO 6000 GPU.

## 6. Statistical tests

```bash
python scripts/compare.py --tag nested/final --fields dmg_rc
python scripts/compare.py --tag nested/final --fields dmg_rc --metric rps
python scripts/compare.py --tag nested/final --fields dmg_rc --metric qwk_event
python scripts/compare.py --tag nested/final --fields dmg_rc --family ablations
```

`compare.py` runs the paired bootstrap stratified by earthquake with 10,000 resamples. The Holm adjustment covers the models in
`results/nested/final`.

## Retrain the deployment model

```bash
python scripts/train_deploy.py
```

The script retrains the five supervised MIL branches of the deployment model on all seven surveys with the settings in
`release/model/config.json` and writes the weights to `release/model`. The settings were selected by leave-one-earthquake-out
cross-validation over the seven surveys.
