# Q3 — Automatic Tone Matching

**Alphatec AI Technical Assignment**  
**Author:** Ark Srivastava

## Overview

This project estimates the ten equalizer (EQ) gains applied to a piece of audio and attempts to restore it by applying the inverse EQ. It supports two methods:

- **Reference-based matching:** estimates the gains mathematically using the original and equalized audio.
- **No-reference matching:** predicts gains from the equalized audio alone using a trained Ridge Regression model.

Both methods run on a laptop CPU. No external AI service, API key or GPU is needed.

## Technology stack

Python 3.12, NumPy, SciPy, SoundFile, scikit-learn, pandas, Matplotlib and joblib. Package versions are pinned in `requirements.txt`.

## Quick start

From the root of the assignment repository:

```bash
cd q3_tone_matching
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `venv\Scripts\Activate.ps1` instead. The project was tested on macOS using Python 3.12.5.

The submitted model, processed datasets and demonstration WAVs allow the following commands to run without downloading the original recordings or retraining.

### 1. With a reference

```bash
python match_eq.py outputs/equalized.wav --reference outputs/clean.wav
```

### 2. Without a reference

```bash
python match_eq.py outputs/equalized.wav
```

Both print the estimated EQ and inverse correction in dB and write `restored.wav`. To keep both outputs for comparison:

```bash
python match_eq.py outputs/equalized.wav --reference outputs/clean.wav --output outputs/restored_reference.wav
python match_eq.py outputs/equalized.wav --output outputs/restored_ml.wav
```

On macOS, listen with `afplay outputs/clean.wav`, `afplay outputs/equalized.wav`, `afplay outputs/restored_reference.wav` and `afplay outputs/restored_ml.wav`.

To use your own WAV:

```bash
python match_eq.py input.wav
python match_eq.py input.wav --reference ref.wav
```

Use a sample rate of at least 40 kHz (44.1 or 48 kHz recommended). Reference and input must be the same recording and clip length. The ML method resamples to 44.1 kHz for inference and averages predictions across 3-second clips for longer audio. Output retains the input sample rate and channels. Output volume may be reduced to prevent clipping.

### 3. Reproduce the evaluation

```bash
python evaluate.py
```

This loads the trained model and the 500 held-out examples. It writes `evaluation.csv`, the per-band MAE chart and three EQ comparison plots to `plots/`.

For the reference demo alone, run `python reference_match.py`.

## Approach

1. **Data:** Select 60 recordings (30 seconds each) from the [Freetzan dataset](https://huggingface.co/datasets/gclef-cmu/freetzan). Convert to 44.1 kHz mono WAV.
2. **Augmentation:** Split into non-overlapping 3-second clips. Independently sample each band gain uniformly between −12 and +12 dB and apply a frequency-domain graphic EQ.
3. **Features:** Estimate average power with Welch's method; extract 64 log-frequency-band log-power values from 20 Hz to 20 kHz.
4. **Reference method:** Calculate the modified-to-original average spectral power ratio in dB and fit the ten gains using weighted least squares.
5. **ML method:** Compare Ridge Regression, Random Forest and a small MLP using artist-grouped validation. Select the lowest-MAE model and refit it on all training examples.
6. **Restoration:** Negate the estimated gains and apply the resulting correction curve.

The octave-band centers are 31.25, 62.5, 125, 250, 500, 1,000, 2,000, 4,000, 8,000 and 16,000 Hz. Gains are interpolated on a logarithmic frequency scale.

## Data split and reproducibility

| Split | Source tracks | Original duration | 3-second clips | Variations per clip | Examples |
|---|---:|---:|---:|---:|---:|
| Training | 50 | 25 min | 500 | 6 | 3,000 |
| Held-out testing | 10 | 5 min | 100 | 5 | 500 |
| Total | 60 | 30 min | 600 | — | 3,500 |

No source tracks or artist IDs/names overlap between the training and test splits. The 3,000 training examples were further split into 2,400 training and 600 validation examples by artist group when comparing models. The selected model was then refit on all 3,000 examples. The held-out set was not used for model selection.

The source manifest records track IDs, titles, artists, source URLs, individual licenses and local file paths. The metadata filter permits commercial use and derivatives. Raw recordings are not distributed with this repository.

If needed, regenerate the data and retrain:

```bash
python download_data.py
python equalizer.py
python generate_dataset.py
python train_model.py
python evaluate.py
```

Data selection and augmentation use fixed random seeds (42, with 43 for test augmentation). The downloader uses the upstream dataset, so the exact downloaded selection could change if upstream records or availability change. Keep the submitted manifest and processed arrays for reproducing the reported evaluation.

The bundled 3-second audio demo comes from track 10034, “Promenade Moderato comodo e con delicatezza,” performed by Skidmore College Orchestra. It is marked Public Domain in the Freetzan source metadata; the clip is resampled and equalized for demonstration. Attribution and source links are listed in the manifest.

## Results

### Model selection (validation)

| Method | Mean absolute error (dB) |
|---|---:|
| Zero-gain baseline | 6.0035 |
| Ridge Regression | **4.4167** |
| Random Forest | 4.9695 |
| MLP Regressor | 5.0965 |

The complete model-comparison and final refit process took 3.79 seconds on the author's MacBook Air M1. The MLP reached the 300-iteration cap without convergence; Ridge performed best and was selected.

### Final held-out test (500 examples)

| Method | Overall MAE (dB) |
|---|---:|
| Zero-gain baseline | 6.1085 |
| Ridge Regression | 4.3268 |
| Reference method | 0.0029 |

The no-reference model reduced MAE by **29.17%** relative to the zero-gain baseline and improved on the baseline in all ten bands. This is an error reduction, not a classification accuracy.

![Per-band MAE](plots/per_band_mae.png)

The three fixed evaluation examples are numbered 1, 251 and 500. See the plots below:

- [Test example 1](plots/eq_example_1.png)
- [Test example 251](plots/eq_example_2.png)
- [Test example 500](plots/eq_example_3.png)

Full per-band values are in [evaluation.csv](evaluation.csv).

## Project structure

```text
q3_tone_matching/
├── download_data.py
├── equalizer.py
├── features.py
├── reference_match.py
├── generate_dataset.py
├── train_model.py
├── match_eq.py
├── evaluate.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── REPORT.md
├── evaluation.csv
├── data/
│   ├── source_manifest.csv
│   └── processed/
│       ├── train.npz
│       └── test.npz
├── models/
│   └── eq_model.joblib
├── outputs/
│   ├── clean.wav
│   └── equalized.wav
└── plots/
    ├── per_band_mae.png
    ├── eq_example_1.png
    ├── eq_example_2.png
    └── eq_example_3.png
```

## Limitations

- Original tone is not uniquely identifiable from equalized audio alone. The model can confuse musical content and recording characteristics with EQ.
- The hardest test bands were 62.5 Hz, 125 Hz and 16 kHz; some recordings have naturally variable bass or limited high-frequency energy.
- The reference method's near-zero error is for the synthetic interpolation-based EQ used in the dataset. Hardware/parametric EQ, mismatched recordings, compression, gain changes and clipped signals may reduce accuracy. Exact restoration is not guaranteed.
- The model applies one correction curve across the entire recording; time-varying EQ is not handled.
- Training was measured on the author's MacBook Air M1, not on a free Colab runtime. Five-parametric-filter approximation was not implemented.

Future improvements include more diverse training tracks, spectral-shape features, evaluation against alternative EQ designs and robust reference matching.

## Technical report

See [REPORT.md](REPORT.md) for the one-page technical summary.
