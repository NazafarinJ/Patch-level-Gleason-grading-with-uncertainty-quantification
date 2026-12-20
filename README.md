# Patch-level Gleason grading with uncertainty quantification

CP8321 mini-project 6.

We train a ResNet-18 to classify prostate biopsy patches from SICAPv2 into four classes: benign (NC), Gleason 3, Gleason 4 and Gleason 5. On top of the classifier we estimate uncertainty with MC dropout and a deep ensemble, and check whether the uncertain patches are the ones worth sending to a pathologist.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The data is not in the repo. Download SICAPv2 and put it next to the repo folder like this:

```
GleasonProject/
    data/SICAPv2/      (images, masks, partition, wsi_labels.xlsx)
    Patch-level-Gleason-grading-with-uncertainty-quantification/
```

If your data is somewhere else, use `--data-root` or set the `SICAP_ROOT` environment variable.

To check that the data loads:

```
python dataset.py --small 200
```

## Data split

We use the official patient-wise split that comes with SICAPv2 (fold Val1 for train/val and the official test set), so no patient appears in more than one split.

| Split | Patches | Patients | NC | G3 | G4 | G5 |
|---|---|---|---|---|---|---|
| Train | 7,472 | 56 | 3,088 | 1,204 | 2,662 | 518 |
| Val | 2,487 | 18 | 685 | 625 | 979 | 198 |
| Test | 2,122 | 21 | 644 | 393 | 853 | 232 |

Cribriform patches (G4C) are counted as G4. Since G5 is rare, the loss uses class weights computed from the training set (NC 0.605, G3 1.551, G4 0.702, G5 3.606).

Training images are randomly cropped, flipped, rotated, colour-jittered and occasionally blurred. Validation and test images are only resized.

## Files

- `dataset.py`: data loading, split, augmentation and class weights
- `train.py`: trains ResNet-18 (baseline, deep ensemble and the dropout model) and saves predictions and logits
- `mc_dropout.py`: runs MC dropout inference with the trained dropout model (30 passes per patch) and saves the predictions
- `results_io.py`: saves and loads prediction files in a common format, and computes entropy and mutual information
- `metrics.py`: accuracy, confusion matrix, per-class AUC, QWK and calibration (ECE, reliability diagrams)
- `uncertainty_analysis.py`: compares uncertainty with correctness and computes accuracy at different coverage levels
- `uncertainty_heatmaps.py`: draws slide-level maps of the true grade, predicted grade, entropy and mutual information
- `make_fake_results.py`: makes fake prediction files for testing the evaluation scripts
- `train.py`: trains ResNet-18 (baseline, deep ensemble and optional dropout model) and saves predictions and logits

## Training

Train the baseline and 5-seed deep ensemble:
```
python train.py --epochs 15 --seeds 0 1 2 3 4 --num-workers 4
```


Train a single model with dropout for MC dropout inference:
```
python train.py --epochs 15 --seeds 0 --dropout 0.2 --num-workers 4 --out-dir results/run_dropout --checkpoints-dir checkpoints_dropout
```


Defaults are `epochs=15`, `batch_size=32`, `lr=1e-4` and `weight_decay=1e-4`, all can be changed via CLI flags by chaning command as follows for instance:
```
python train.py --epochs 15 --seeds 0 1 2 3 4 --lr 1e-4 --weight-decay 1e-4 --dropout 0.2 --num-workers 4 --out-dir results/run_dropout --checkpoints-dir checkpoints_dropout
```

Checkpoints (`*.pt`) are saved locally and not tracked by git.

## Training

Train the baseline and the 5-seed deep ensemble (the seed 0 model doubles as the baseline):

```
python train.py --epochs 15 --seeds 0 1 2 3 4 --num-workers 4
```

Train a single model with a dropout layer for MC dropout:

```
python train.py --epochs 15 --seeds 0 --dropout 0.2 --num-workers 4 --out-dir results/run_dropout --checkpoints-dir checkpoints_dropout
```

The defaults are 15 epochs, batch size 32, learning rate 1e-4 and weight decay 1e-4. You can change any of them from the command line, for example to try a smaller learning rate:

```
python train.py --epochs 15 --seeds 0 --lr 3e-5 --weight-decay 1e-4 --num-workers 4 --out-dir results/run_lr3e-5 --checkpoints-dir checkpoints_lr3e-5
```

Checkpoints (`*.pt`) are saved locally and are not tracked by git.

## Saving predictions

Each method saves its test-set predictions with `save_results` to `results/<method>.csv`:

```python
from results_io import save_results

save_results("results/baseline.csv", names, labels, probs)
save_results("results/mc_dropout.csv", names, labels, samples.mean(0), samples=samples)
save_results("results/ensemble.csv", names, labels, members.mean(0), samples=members)
```

`probs` has shape [N, 4]. `samples` holds all MC dropout passes [T, N, 4] and `members` holds the ensemble predictions [5, N, 4].

## Evaluation

```
python metrics.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv --out results/metrics
python uncertainty_analysis.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv --out results/uncertainty
```
The first command writes the classification and calibration metrics and the reliability diagrams. The second writes the uncertainty plots, the coverage curves and the confident/uncertain confusion matrices. The `results/` folder is not tracked by git.
## Team

- **Nazafarin Jalilian**: repository and data pipeline, shared results format, evaluation and calibration analysis, final tables and figures
- **Maximilian Nesan**: model training pipeline, hyperparameter and augmentation runs, baseline and deep ensemble
- **Dima Tawfik**: MC dropout implementation and inference, dropout-rate comparison, and uncertainty analysis figures and heatmaps


