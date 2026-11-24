# 1D vs 2D Representations for Environmental Sound Classification

We compare a raw-waveform CNN (1D) with a Log-Mel spectrogram CNN (2D) on UrbanSound8K, look at what each
of them learns, and test whether combining the two helps. A third input, Gramian Angular / Markov
Transition Fields computed from the signal envelope, serves as a non-spectral 2D baseline.
All results use the official UrbanSound8K 10-fold cross-validation.

## Results

Mean ± standard deviation over the 10 test folds.

| Model | Input | Params (M) | MACs (G) | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|---|---|
| `1D_CNN` | Raw waveform | 0.36 | 0.18 | 65.7 ± 5.0 | 66.8 ± 4.6 |
| `2D_Mel` | Log-Mel spectrogram | 1.01 | 0.28 | 74.2 ± 4.7 | 74.9 ± 5.1 |
| `Fusion_1D2D` | Waveform + Log-Mel | 1.41 | 0.46 | 73.8 ± 5.4 | 74.3 ± 5.3 |
| `LateFusion_1D_2D` | Waveform + Log-Mel (averaged probabilities) | 1.38 | 0.46 | 75.4 ± 4.9 | 76.0 ± 4.7 |
| `2D_Matrix` | GAF/MTF of the log-RMS envelope | 1.01 | 0.28 | 43.4 ± 3.5 | 44.7 ± 3.3 |

Paired Wilcoxon tests over folds with Holm correction (p < 0.05): 2D > 1D, Fusion > 1D and 2D > GAF/MTF are
significant. Fusion, late fusion and 2D do not differ significantly.

Observations:

* The first layer of the 1D network learns band-pass filters whose center frequencies follow the Mel scale
  (`results/figures/filterbank_1d`).
* The 1D and 2D embeddings are only partly similar (linear CKA ≈ 0.53). 6.6 % of the clips are classified
  correctly only by the 1D model and 15 % only by the 2D model.
* The envelope-only GAF/MTF model recognises impulsive events (gun shot, F1 0.84) but not tonal ones
  (siren, F1 0.21).
* `air_conditioner` is the hardest class for every model.

## Outputs

`results/tables/`

| File | Content |
|---|---|
| `summary_metrics.csv` | Parameters, MACs, accuracy, Macro-F1, cluster metrics |
| `per_fold_metrics.csv` | All metrics for every fold |
| `per_class_f1.csv` | F1 per class and model |
| `confusion_{model}_raw.csv`, `_norm.csv` | Confusion matrices summed over the 10 test folds (8,732 clips) |
| `representation_redundancy.csv` | CKA, mean \|PCC\| and mutual information between 1D and 2D embeddings |
| `error_overlap.csv` | Share of clips classified correctly by 1D only, 2D only, both, neither |
| `significance.csv` | Paired Wilcoxon and t-tests, Holm-corrected |
| `gradcam_examples.csv` | Clips used in the Grad-CAM figure |

`results/figures/` (PNG at 300 DPI and vector PDF)

| File | Content |
|---|---|
| `tsne_cm_all`, `tsne_cm_{model}` | t-SNE of fold-10 test embeddings and the aggregated confusion matrix |
| `filterbank_1d` | Frequency responses of the learned 1D filters compared with the Mel scale |
| `gradcam_2d_mel` | Grad-CAM of the 2D model, one example per class |

`results_early_stopping/` contains our first run, which used early stopping (patience 15). With a 60-epoch
cosine schedule this stopped training around epoch 19 while the learning rate was still high, and in some
folds a noisy validation peak at epoch 4 was kept as the final model. We therefore switched to training
every model for the full 60 epochs and evaluating the last epoch. The decision was based on the
validation curves only; the first run is kept for reference.

## Setup

Tested on Windows 11, Python 3.14 and an RTX 5090.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
```

`torchaudio` has no builds for recent torch versions, so resampling is done with `soxr` and the Log-Mel
frontend with `torch.stft` and a `librosa` Mel filter bank.

## Dataset

UrbanSound8K (8,732 clips, about 6 GB), Zenodo record 1203745:

```powershell
curl.exe -L -o data/UrbanSound8K.tar.gz "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1"
tar -xzf data/UrbanSound8K.tar.gz -C data
```

Expected layout: `data/UrbanSound8K/audio/fold1..fold10/*.wav` and
`data/UrbanSound8K/metadata/UrbanSound8K.csv`.

## Reproducing the results

The full pipeline takes about 1.5 hours on an RTX 5090.

```powershell
.venv\Scripts\python scripts/prepare_data.py              # cache waveforms (22.05 kHz, 4 s)
.venv\Scripts\python scripts/prepare_data.py --gafmtf     # GAF/MTF images
.venv\Scripts\python scripts/train.py --model 1d --folds 1-10
.venv\Scripts\python scripts/train.py --model 2d --folds 1-10
.venv\Scripts\python scripts/train.py --model fusion --folds 1-10
.venv\Scripts\python scripts/train.py --model matrix --folds 1-10
.venv\Scripts\python scripts/evaluate.py                  # tables and figures
.venv\Scripts\python scripts/gradcam.py                   # Grad-CAM figure
.venv\Scripts\python scripts/significance.py              # significance tests
```

## Protocol

* Fold k is the test fold, fold (k mod 10) + 1 is the validation fold, the other 8 folds are used for
  training. The split is checked for overlap in code.
* Clips are resampled to 22,050 Hz, converted to mono and padded or center-cropped to 4 s.
* Normalization statistics come from the training folds only.
* Augmentation: random circular shift (±0.5 s) and gain (±6 dB).
* AdamW (lr 1e-3, weight decay 1e-2), 3 warm-up epochs then cosine decay, batch size 64, 60 epochs,
  seed 42. The validation fold is only used to monitor training.
* t-SNE uses the fold-10 test set; confusion matrices are summed over all test folds.

All parameters are in `configs/experiment.yaml`.

## Repository layout

```text
configs/experiment.yaml   experiment parameters
src/                      data loading, transforms, models, metrics, plotting
scripts/                  data preparation, training, evaluation, Grad-CAM, significance tests
results/                  tables and figures
```

`data/` and `checkpoints/` are not tracked; they are recreated by the commands above.
