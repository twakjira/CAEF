# Installation

## Requirements

- Linux with Python 3.10. The code was tested with the package versions in `requirements.txt`.
- An NVIDIA GPU is recommended. The image encoders can run on a CPU at a much lower speed.
- About 5 GB of disk space for the DINOv2 and SigLIP encoders, downloaded from Hugging Face on first use.

## Environment

```bash
git clone https://github.com/twakjira/CAEF.git
cd CAEF/release
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches the CUDA version of the machine, following the instructions at
[pytorch.org](https://pytorch.org/get-started/locally/), if the default build in `requirements.txt` does not match.

## Folder layout

```text
CAEF/
  release/
    code/
      hct/         model components, baselines, metrics, and data loading
      scripts/     features, component classifiers, nested evaluation, statistical tests, and retraining
    data/          building grades and photograph list of the seven surveys
    audit/         PEER Hub ImageNet images excluded from training
    model/         settings of the deployment model and photograph role prototypes
```
