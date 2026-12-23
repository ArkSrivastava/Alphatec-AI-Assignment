# Q3 — Automatic Tone Matching

Estimate and undo the ten graphic-EQ gain settings in a WAV file using
either a clean reference or a small machine learning model. Runs on CPU.

## Setup

Python 3.12 was used on the MacBook. Install the nine pinned dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Quick start

If the local trained model and demo audio are present:

```bash
python match_eq.py outputs/equalized.wav
python match_eq.py outputs/equalized.wav --reference outputs/clean.wav
python match_eq.py outputs/equalized.wav --output outputs/restored_ml.wav --parametric
```

The default writes `restored.wav`. The optional five-filter mode applies
the fitted peaking EQ filters and reports their frequency, gain, Q, MAE
and RMSE relative to the predicted ten-band correction.

Use `--ignore-overall-gain` with `--reference` for recordings that were
volume-normalized. This removes the median estimated gain, so it corrects
relative tone rather than recovering absolute gain. A warning about a
possible gain offset is not proof of normalization.

Input audio and reference must have sample rates of at least 40 kHz.
Small length differences up to 50 ms are trimmed for analysis, but the
recordings must be aligned and represent the same content.

## Training and evaluation

If the existing dataset arrays are available, use them without downloading
audio. They contain raw 64-bin log-power features and 10-band labels.

```bash
python train_model.py
python evaluate.py
```

If arrays are missing, obtain the permitted 60 source clips listed in
`data/source_manifest.csv` using `download_data.py`, then run:

```bash
python generate_dataset.py
python train_model.py
python evaluate.py
```

Do not change the split after looking at test results. The existing
manifest records the source tracks and artist groups. The data-generation
script checks for overlap.

Re-run the optional evaluation and held-out listening demo if the 10 raw
test tracks remain locally available:

```bash
python evaluate.py --extras
python equalizer.py
```

The demo uses track 148096, from the held-out split. `equalizer.py`
recreates clean and equalized 3-second WAV files with a known EQ curve.
The bundled demonstration is for listening; the 500-example evaluation
uses stored held-out features/reference estimates.

### Colab model training

Upload `train_model.py`, `features.py` and
`data/processed/train.npz` in their original folder structure, then
run `python train_model.py` from that folder. It uses NumPy, SciPy,
Scikit-learn, Joblib and Threadpoolctl; no GPU is needed. Use compatible
versions and record the environment and actual timing. Local model
selection results do not establish the Colab runtime. A Colab verification
attempt was blocked by a runtime connection/endpoint error, so no Q3 Colab
timing is claimed.

## Approach

- 60 music recordings of 30 seconds; 50 train tracks and 10 test tracks
  with separate artists.
- 3,000 training and 500 held-out 3-second examples; random ten-band
  EQ gains from -12 to +12 dB.
- Reference: weighted least squares on the ratio of Welch power spectra.
- No reference: 64 log-frequency bins. Mean-centering removes a common
  log-power offset, improving robustness to clip loudness. The model
  handles this transform inside its pipeline.
- Compare raw, centered and centered-plus-difference features and tune
  Ridge regularization with 5-fold artist-grouped cross-validation.
  Compare Ridge, Random Forest and MLP on the selected centered variant.
  Raw features are retained as a baseline, not a deployment candidate.

## Results

The following numbers were measured on the MacBook Air M1 on
23 December 2026 after retraining and running `evaluate.py --extras`.

| 5-fold validation candidate | Mean MAE (dB) |
|---|---:|
| Raw Ridge, alpha 100 | 4.2214 |
| Centered Ridge, alpha 500 | 4.2706 |
| Centered + differences Ridge, alpha 1000 | 4.3190 |
| Random Forest, centered | 4.9600 |
| MLP, centered | 4.9609 |

Centered Ridge was selected for volume robustness, accepting a small
validation performance trade-off compared with raw features. Its validation
MAE was 4.2706 ± 0.1086 dB. No held-out examples were used for model selection.

| Held-out method | MAE (dB) |
|---|---:|
| Zero-gain baseline | 6.1085 |
| No-reference, centered Ridge | 4.3236 |
| Reference matching | 0.0029 |

The no-reference model reduced error by 29.22% over the zero baseline.
The largest per-band prediction errors were at 62.5 Hz (5.0029 dB),
125 Hz (4.8907 dB) and 16 kHz (4.5752 dB).

On 50 predicted corrections, five peaking filters approximated the
ten-band correction with 0.9019 dB mean MAE and 1.4497 dB mean RMSE.
On a separate stress test with 50 cascaded biquad EQ examples from
held-out tracks, MAE against nominal band controls was 4.3438 dB for ML
and 1.2267 dB for reference matching. Those nominal controls are not
identical to the sampled frequency response. Near-perfect reference
accuracy on the original synthetic EQ family should not be interpreted
as real-world recovery accuracy.

Model comparison and training took 14.80 seconds on the MacBook CPU.
Flat and inverse EQ waveform checks passed (RMSE 1.536e-16 and 4.097e-16).
The held-out demonstration successfully ran reference, ML, parametric
and relative-gain modes. Q3 Colab verification was attempted but blocked
by a runtime connection error; no Colab timing is reported.

## Figures and results

- `evaluation.csv`: per-band MAE
- `evaluation_summary.json`: measured overall and optional results
- `models/training_summary.json`: validation scores and selection
- `plots/per_band_mae.png`: labelled three-method comparison
- `plots/eq_example_1.png` to `eq_example_3.png`: held-out examples
- `plots/parametric_fit_example.png`: optional five-filter fit

## Limitations

The reference method is almost exact on the synthetic FFT EQ used to create
the dataset, not on every real EQ. An unknown overall gain cannot be
separated from uniform EQ; mean-centering discards this absolute level
cue. The MP3 spectrum floor is reached in 6.8% and 9.2% of the two highest
test bins. Four of ten test tracks are classical; hip-hop and folk do not
appear in the test group. Low-frequency variation and missing treble
content make some bands difficult to estimate. Confidence on unseen
hardware or different music genres has not been established.

## Files

- `download_data.py` and `generate_dataset.py`: select and prepare audio.
- `features.py`: Welch spectrum and feature normalization.
- `equalizer.py`: ten-band EQ and held-out demo.
- `train_model.py`: model comparison, tuning, and final training.
- `reference_match.py`: calculate EQ using the original recording.
- `match_eq.py`: command-line prediction and restoration.
- `evaluate.py`: held-out evaluation and optional stress tests.
- `parametric.py`: fit and apply five peaking filters.

## Sources and attribution

Dataset: Freetzan (https://huggingface.co/datasets/gclef-cmu/freetzan).
The source manifest records track-level licenses and attribution.

Demo: "Mirin Dajo" by Zoliborz, track 148096, CC BY 4.0 (according to
the dataset metadata). Source:
http://freemusicarchive.org/music/Zoliborz/Mirin_Dajo/01_Mirin_Dajo
License: https://creativecommons.org/licenses/by/4.0/
Changes: extract first 3 seconds, convert to mono/44.1 kHz, and
apply the documented synthetic EQ. Keep this attribution with demo audio.
Raw recordings are not committed.

**Author:** Ark Srivastava
