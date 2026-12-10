# Data and released files

## Sources

| Source | Use | Terms |
|---|---|---|
| [DataCenterHub 454](https://doi.org/10.7277/ACX0-DG18): Düzce 1999, Bingöl 2003, Pisco 2007, Haiti 2010 | Evaluation | CC BY-SA 3.0 |
| [DataCenterHub 537](https://doi.org/10.7277/Z82F-0728): Gorkha 2015 | Evaluation | CC BY-SA 3.0 |
| [DataCenterHub 535](https://doi.org/10.7277/ZFK0-Q384): Ecuador 2016 | Evaluation | CC BY-SA 3.0 |
| [DataCenterHub 534](https://doi.org/10.7277/P1TB-XC21): Meinong 2016 | Evaluation | CC BY-NC-SA 4.0 |
| [DataCenterHub 332](https://doi.org/10.7277/12V8-1K77): 1999 earthquakes in Türkiye | Overlap audit only | CC BY-NC-SA 2.5 |
| [PEER Hub ImageNet](https://apps.peer.berkeley.edu/phi-net/) | Component classifiers | CC BY-NC-SA 4.0 |

The photographs are not redistributed. The files in `release/data`, `release/audit`, and `release/model` are derived from
these sources and are provided for non-commercial use with attribution under CC BY-NC-SA 4.0 (`release/LICENSE-DATA.md`). The
source code is released under the MIT License (`release/LICENSE`).

## Downloads

The predictions of CAEF, the recorded grades, and the overlap audit results can be downloaded from the project page. The formats
are described in the sections below.

| Predictions | Content |
|---|---|
| [CAEF.csv](https://twakjira.github.io/CAEF/files/predictions/CAEF.csv) | Grade probabilities of CAEF for every photographed building |
| [recorded_grades.csv](https://twakjira.github.io/CAEF/files/predictions/recorded_grades.csv) | Recorded structural grades of the 724 graded buildings |

| Audit file | Content |
|---|---|
| [confirmed_matches.csv](https://twakjira.github.io/CAEF/files/audit/confirmed_matches.csv) | PEER Hub ImageNet images matched to reconnaissance photographs after the geometric verification |
| [photometric_check.csv](https://twakjira.github.io/CAEF/files/audit/photometric_check.csv) | Normalized cross-correlation of the matched image pairs |
| [exclude_hashes.json](https://twakjira.github.io/CAEF/files/audit/exclude_hashes.json) | PEER Hub ImageNet images removed from training |
| [control.json](https://twakjira.github.io/CAEF/files/audit/control.json) | Similarity distributions of the positive and negative controls |
| [event_attribution.csv](https://twakjira.github.io/CAEF/files/audit/event_attribution.csv) | Earthquake attribution probabilities of every PEER Hub ImageNet image |
| [event_exclusion.json](https://twakjira.github.io/CAEF/files/audit/event_exclusion.json) | Attribution thresholds and PEER Hub ImageNet images excluded for each test earthquake |

## release/data

`buildings.csv` lists the 903 buildings of the seven surveys. Of these, 773 buildings have photographs, and 724 of the 773
have a recorded structural grade.

| Column | Meaning |
|---|---|
| `building_id` | Dataset number and experiment identifier of DataCenterHub |
| `event` | Earthquake |
| `dmg_rc` | Recorded structural damage grade: 0 none, 1 light, 2 moderate, 3 severe or collapse; empty when not recorded |
| `dmg_mas` | Recorded masonry wall damage grade on the same scale |

`photos.csv` lists the 27,553 reconnaissance photographs in the order of the features.

| Column | Meaning |
|---|---|
| `building_id` | Building of the photograph |
| `path` | Path below `$CAEF_SURVEY_ROOT` |
| `dataset` | DataCenterHub dataset number |
| `used` | 1 for photographs kept by the photograph filter, 0 for unreadable files and photographs classified as documents, and empty for the photographs used only in the overlap audit, including seven building folders without a record in the survey tables |

## Predictions

`CAEF.csv` has one row per building, with the columns `building_id`, `earthquake`, `p_none`, `p_light`, `p_moderate`, and
`p_severe`. Every probability was predicted when the earthquake of the building was the test earthquake.
`recorded_grades.csv` lists the recorded structural grades of the 724 graded buildings. The label `Nepal2015` denotes the Gorkha 2015
earthquake, and `Taiwan2016` denotes the Meinong 2016 earthquake.

In the source surveys, the folders of 20 buildings, in nine groups of two to four buildings of the same survey, contain the
same photographs, and the buildings of a group are assigned the same probabilities. Since each survey forms one fold of the
leave-one-earthquake-out cross-validation, the buildings of a group are always in the same fold.

## release/model and release/audit

| File | Content |
|---|---|
| `model/config.json` | Settings of the deployment model, read by `train_deploy.py` |
| `model/photo_roles.npz` | SigLIP text prototypes of the 12 photograph content categories used to exclude documents |
| `audit/exclude_hashes.json` | PEER Hub ImageNet images removed from training by the overlap audit |
| `audit/event_exclusion.json` | Attribution thresholds and PEER Hub ImageNet images excluded for each test earthquake |
