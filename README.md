# Dates Generator Assignment

This repository contains a conditional date generation pipeline for the assignment prompt:
given four input conditions, generate any valid date in the range `1-1-1800` to `31-12-2200`
that satisfies all constraints.

The solution treats the problem as conditional generation over a fixed universe of valid dates.
Each model predicts a continuous date representation, and a constraint-aware projection step maps
the prediction to the nearest valid calendar date that matches the requested day, month, leap-year
flag, and decade.

## Implemented models

The repository includes four neural generators:

1. `cvae` - Conditional Variational Autoencoder
2. `cgan` - Conditional GAN
3. `mdn` - Conditional Mixture Density Network
4. `diffusion` - Conditional denoising diffusion MLP

The first two cover course-style latent generative models, while the latter two are outside-course
conditional generators.

## Repository layout

```text
data/
  data.txt
  example_input.txt
model/
  evaluate.py
  predict.py
  train.py
  config.py
  data.py
  date_utils.py
  metrics.py
  training.py
  models/
    cgan.py
    cvae.py
    diffusion.py
    mdn.py
  weights/
Assignment_1_your_name_your_id.docx
environment.yml
requirements.txt
```

## Setup

Create the environment with either Conda or pip:

```bash
conda env create -f environment.yml
conda activate dates-generator
```

or

```bash
pip install -r requirements.txt
```

## Training

Place `data.txt` under `data/`, then train one of the four models:

```bash
python model/train.py --model cvae --data data/data.txt --epochs 100
python model/train.py --model cgan --data data/data.txt --epochs 150
python model/train.py --model mdn --data data/data.txt --epochs 80
python model/train.py --model diffusion --data data/data.txt --epochs 120
```

Each run writes checkpoints and a JSON history file under `model/weights/<model_name>/`.

## Inference

The assignment-required inference entrypoint is:

```bash
python model/predict.py -i data/example_input.txt -o predictions.txt
```

Optional arguments:

- `--model`: one of `cvae`, `cgan`, `mdn`, `diffusion`
- `--weights-dir`: checkpoint directory override
- `--samples-per-condition`: number of raw samples to draw before constraint projection

## Evaluation

```bash
python model/evaluate.py --model mdn --data data/data.txt
```

The evaluation script reports:

- constraint satisfaction rate after projection
- mean distance to the held-out labeled date in normalized date space
- unique generation ratio
- exact-match rate against the reference date (reported only as a secondary signal)

## Notes

- The dataset is not committed here, so training and report figures must be generated locally
  after placing the provided assignment files under `data/`.
- `model/predict.py` includes a safe fallback sampler so every output line still satisfies the
  calendar constraints even if a model sample is imperfect.
