# CAEF

CAEF (component-anchored evidence fusion) grades the structural damage of reinforced concrete buildings from the unordered
photograph sets collected in post-earthquake reconnaissance surveys. Each building is assigned one of the four grades of the
survey guideline, namely none, light, moderate, or severe, with collapse merged into severe. The model is designed for an earthquake
without labeled buildings. The predicted grades of the earthquake are anchored to component damage knowledge transferred from
PEER Hub ImageNet, while a multiple-instance learning (MIL) branch trained on previous surveys ranks the buildings.

![Architecture of CAEF](https://twakjira.github.io/CAEF/assets/fig01_architecture.jpg)

## What the repository provides

| Item | Location | Description |
|---|---|---|
| Evaluation code | `release/code/hct`, `release/code/scripts` | Feature extraction, component classifiers, nested leave-one-earthquake-out evaluation, statistical tests, and retraining of the deployment model |
| Input files | `release/data`, `release/audit`, `release/model` | Building and photograph lists, PEER Hub ImageNet exclusion lists, and settings of the deployment model |
| Predictions and audit results | [Downloads](data.md#downloads) | Grade probabilities of CAEF, recorded grades, and overlap audit results, downloadable from the project page |

## Results

In leave-one-earthquake-out cross-validation on 724 graded buildings from seven earthquakes, with nested hyperparameter
selection, CAEF reached a quadratic weighted kappa (QWK) of 0.696. The QWK was significantly higher than that of every one of
the 23 baseline models, and the grading error (one minus QWK) was at least 15.4% lower. The ranked probability score of the
grade probabilities was at least 10.1% lower than that of every baseline model. On the 2023 Türkiye survey, evaluated without
any setting selected on the survey, CAEF achieved the highest QWK among the 24 models (0.661).

| Model | QWK | Ranked probability score |
|---|---:|---:|
| CAEF | 0.696 | 0.135 |
| CLAM-SB (EM) | 0.641 | 0.152 |
| CLAM-SB | 0.623 | 0.150 |
| PEER Hub ImageNet probe | 0.616 | 0.150 |
| Gated attention MIL (EM) | 0.615 | 0.156 |

## Where to start

- [Installation](installation.md) sets up the environment.
- [Method](method.md) summarizes the model.
- [Reproducing the results](reproduce.md) lists the steps from the public data to the main results.
- [Data and released files](data.md) describes the data sources, terms of use, and file formats.

## License

The source code is released under the MIT License. The derived data are provided for non-commercial use
with attribution under CC BY-NC-SA 4.0, following the terms of the data sources listed in
[Data and released files](data.md).

## Citation

```bibtex
@article{wakjira2026caef,
  title   = {Multiple-instance learning anchored to component damage knowledge for structural damage grading of reinforced concrete buildings across earthquakes},
  author  = {Wakjira, Tadesse G. and Goshu, Hana L.},
  journal = {Under Review},
  year    = {2026}
}
```

The project page is available at [twakjira.github.io/CAEF](https://twakjira.github.io/CAEF/).
