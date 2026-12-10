<div align="center">

# CAEF

---

### Multiple-instance learning anchored to component damage knowledge for structural damage grading of reinforced concrete buildings across earthquakes

[![Project Page](https://img.shields.io/badge/PROJECT-PAGE-blue?style=for-the-badge)](https://twakjira.github.io/CAEF/)
[![Paper](https://img.shields.io/badge/PAPER-UNDER%20REVIEW-red?style=for-the-badge)](https://twakjira.github.io/CAEF/)
[![Data](https://img.shields.io/badge/DATA-PUBLIC-brightgreen?style=for-the-badge)](#data)
[![Docs](https://img.shields.io/badge/DOCS-MANUAL-orange?style=for-the-badge)](https://twakjira.github.io/CAEF/manual/)

[Tadesse G. Wakjira](https://www.ai4riselab.com), [Hana L. Goshu](https://hanagoshu.com)

*Under Review*

</div>

## Overview

Engineers grade the structural damage of every surveyed building from its photographs, while models trained on
previous surveys inherit the grade distribution of those surveys. CAEF anchors the predicted grades of each earthquake to component
damage knowledge transferred from PEER Hub ImageNet through a quantile of the photograph evidence. A multiple-instance
learning branch, selected for each test earthquake, ranks the buildings within each earthquake.

<p align="center"><img src="docs/assets/fig01_architecture.jpg" width="820" alt="Architecture of CAEF with the outputs of an example building"></p>

In leave-one-earthquake-out evaluation on 724 graded buildings from seven earthquakes, CAEF reached a quadratic weighted
kappa of 0.696, significantly higher than that of all 23 baseline models, with a grading error at least
15.4% lower. The ranked probability score of its grade probabilities was at least 10.1% lower than that of every
baseline model. On the 2023 Türkiye survey, evaluated without any setting selected on the survey, CAEF achieved the highest
quadratic weighted kappa among the 24 models (0.661).

The project page is available at https://twakjira.github.io/CAEF/.

## Contents

The `release/` folder of this repository contains the scripts from the feature extraction to the nested leave-one-earthquake-out
evaluation, the statistical tests, and the retraining of the deployment model. The [documentation](https://twakjira.github.io/CAEF/manual/) describes the
environment and the reproduction of the evaluation.

## Architectural contributions

| Module | Description |
|---|---|
| M1. Component evidence | Linear classifiers on fixed DINOv2 and SigLIP features predict the PEER Hub ImageNet damage level of every photograph. |
| M2. Anchored transfer branch | A quantile above the median of the photograph exceedance probabilities gives the anchored logits of a building. |
| M3. Supervised MIL branch | A multiple-instance learning model, selected among six for each test earthquake and trained on the graded buildings of other earthquakes, ranks the buildings. |
| M4. Event centering | The mean supervised logit of each earthquake is subtracted before the supervised logits are added to the anchored logits. |
| M5. Ordinal output | The fused logits are sorted into monotone exceedance probabilities, and the predicted grade is the median of the grade distribution. |

## Results

The table presents the leave-one-earthquake-out results pooled over 724 graded buildings for CAEF and the ten of the
23 baseline models with the highest QWK. (T) marks transferred evidence, and (EM) marks prior adjustment. The error reduction is the
reduction of one minus QWK, and every difference from CAEF is significant.

| Model | QWK | Ranked probability score | Error reduction (%) |
|---|---:|---:|---:|
| **CAEF** | **0.696** | **0.135** | **N/A** |
| CLAM-SB (EM) | 0.641 | 0.152 | 15.4 |
| CLAM-SB | 0.623 | 0.150 | 19.4 |
| φ-Net probe | 0.616 | 0.150 | 20.8 |
| Gated attention MIL (EM) | 0.615 | 0.156 | 21.0 |
| Gated attention MIL | 0.607 | 0.157 | 22.6 |
| CLAM-SB (T) | 0.606 | 0.158 | 22.9 |
| Gated attention MIL (T) | 0.605 | 0.162 | 23.0 |
| Max pooling (T) | 0.596 | 0.166 | 24.7 |
| DSMIL (EM) | 0.594 | 0.173 | 25.0 |
| DSMIL (T) | 0.589 | 0.163 | 26.0 |

## Data

| Source | Use |
|---|---|
| [DataCenterHub database of reinforced concrete buildings with earthquake damage](https://doi.org/10.7277/ACX0-DG18) | Düzce 1999, Bingöl 2003, Pisco 2007, and Haiti 2010 surveys |
| [DataCenterHub 2015 Nepal earthquake building performance database](https://doi.org/10.7277/Z82F-0728) | Gorkha 2015 survey |
| [DataCenterHub 2016 Ecuador earthquake survey](https://doi.org/10.7277/ZFK0-Q384) | Ecuador 2016 survey |
| [DataCenterHub 2016 Taiwan (Meinong) earthquake survey](https://doi.org/10.7277/P1TB-XC21) | Meinong 2016 survey |
| [2023 Türkiye survey of ACI Committee 133, Pujol et al. (2024)](https://doi.org/10.1177/87552930231211208) | Test on an unseen survey |
| [PEER Hub ImageNet](https://apps.peer.berkeley.edu/phi-net/) | Training of the component classifiers |
| [DataCenterHub survey of the 1999 earthquakes in Türkiye](https://doi.org/10.7277/12V8-1K77) | Overlap audit only |
| [IDEA database](https://doi.org/10.5281/zenodo.15120522) | Validation of the damage level classifier |
| [FEMA P-2335 visual damage state databases](https://doi.org/10.17603/ds2-26gf-dn35) | Validation of the damage level classifier |
| [Reconnaissance photographs of the 2023 Türkiye earthquakes](https://doi.org/10.17603/ds2-m7fv-q625) | Validation of the damage level classifier |

## License

The source code is released under the MIT License. The derived data are provided for non-commercial use
with attribution under CC BY-NC-SA 4.0, following the terms of the data sources listed above.

## Citation

```bibtex
@article{wakjira2026caef,
  title   = {Multiple-instance learning anchored to component damage knowledge for structural damage grading of reinforced concrete buildings across earthquakes},
  author  = {Wakjira, Tadesse G. and Goshu, Hana L.},
  journal = {Under Review},
  year    = {2026}
}
```

## Authors

- [Tadesse G. Wakjira](https://www.ai4riselab.com)
- [Hana L. Goshu](https://hanagoshu.com)

## Development

Developed by the [AI4RISE Lab](https://www.ai4riselab.com).
