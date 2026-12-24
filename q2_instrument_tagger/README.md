# Q2 - Instrument Activity Tagger

An audio classification system that detects musical instruments
in polyphonic audio and estimates their activity intervals.

Developed as part of the Alphatec AI Technical Assignment.

## Features

- Accepts WAV and MP3 audio files of 5–60 seconds.
- Detects eight musical instrument categories.
- Generates instrument confidence scores.
- Estimates instrument start and end times.
- Produces JSON output and spectrogram-based timelines.
- Runs on a laptop CPU without paid APIs.

## Instruments

Singing Voice, Drums, Bass, Acoustic Guitar, Electric Guitar,
Piano, Violin and Saxophone.

## Approach

Audio Input -> Preprocessing -> YAMNet Embeddings ->
Logistic Regression -> Thresholding -> Activity Timeline

The system uses frozen YAMNet embeddings and eight independent
binary classifiers for multi-label instrument classification.
Logistic Regression was selected after comparison with MLP
using validation macro F1-score.

## Dataset

Public datasets: OpenMIC-2018 and IRMAS.

| Split | Clips |
|---|---:|
| Training | 1302 |
| Validation | 299 |
| Testing | 399 |
| Total | 2000 |

Unknown instrument labels are masked during training and
evaluation.

## Installation

Python 3.12 was used for local development.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

No API keys are required.

## Run Instrument Tagging

With the trained classifier available in `models/`:

```bash
python tag.py clip.wav
```

To generate a timeline graph and save JSON:

```bash
python tag.py clip.wav \
  --plot plots/timeline.png \
  --json-out outputs/result.json
```

The first run may download the pretrained YAMNet model.

## Reproduce Training

After obtaining the permitted dataset subsets:

```bash
python -m pip install -r requirements-data.txt
python download_combined.py
python prepare_data.py --source combined
python extract_embeddings.py
python train.py
python evaluate.py
```

The downloader selects a limited subset of OpenMIC and IRMAS
rather than downloading the complete datasets.

## Results

| Metric | Result |
|---|---:|
| Validation Macro F1 - Logistic Regression | 88.93% |
| Validation Macro F1 - MLP | 88.30% |
| Test Macro Precision | 78.57% |
| Test Macro Recall | 90.91% |
| Test Macro F1 | 83.60% |
| Test Macro Average Precision | 89.89% |
| Classifier Training - MacBook M1 | 2.71 s |
| Classifier Training - Google Colab | 14.64 s |
| 30-second CPU Inference | 9.48 s |

Training times use precomputed embeddings and exclude dataset
downloading and feature extraction.

## Timeline Evaluation

Five controlled synthetic audio recordings with known instrument
arrangements were used to compare reference and predicted
activity intervals.

- Mean per-second agreement: 80.58%
- Mean per-clip micro F1: 60.68%
- Mean active IoU: 44.94%

These controlled tests do not replace independently hand-labelled
natural music recordings.

## Evaluation Graphs

![Instrument Performance](plots/pr_f1_per_instrument.png)

![Instrument Confusion](plots/confusion_cooccurrence.png)

## Project Files

| File | Purpose |
|---|---|
| download_combined.py | Download dataset subsets |
| prepare_data.py | Prepare labels and split data |
| extract_embeddings.py | Extract YAMNet embeddings |
| train.py | Train classifiers |
| tag.py | Detect instruments and generate timelines |
| evaluate.py | Evaluate model performance |
| compare_hand_labels.py | Compare reference and predicted timelines |
| config.py | Common configuration |
| scoring.py | Confidence scoring and temporal smoothing |

## Unit Tests

```bash
python -m unittest discover -s tests -v
```

All five unit tests passed.

## Limitations

- Clip-level labels limit temporal prediction accuracy.
- Some dataset labels are incomplete or approximate.
- Bass and electric guitar produce more false positives.
- Independent manual timeline evaluation on natural music
  remains a limitation.
- Dataset and model artifacts are shared only where their
  applicable permissions allow.

## References

- OpenMIC: https://zenodo.org/records/1432913
- IRMAS: https://www.upf.edu/web/mtg/irmas/
- YAMNet: https://tfhub.dev/google/yamnet/1

## Author

Ark Srivastava

## Runnable demonstration sample

samples/demo.wav is an existing locally available excerpt of **Mirin Dajo** by Zoliborz (Freetzan track 148096), CC BY 4.0 according to the Q3 source manifest. Original source: http://freemusicarchive.org/music/Zoliborz/Mirin_Dajo/01_Mirin_Dajo . License: https://creativecommons.org/licenses/by/4.0/ . Prepared as a WAV for the assignment; copied from the Q3 held-out source. This is an inference example, not scored Q2 ground truth.

`python tag.py samples/demo.wav --plot outputs/demo_sample.png`

## Artifact availability and licensing

The submitted experiment uses the combined OpenMIC-2018 and IRMAS dataset, not the legacy MTG-Jamendo option. OpenMIC is CC BY 4.0; IRMAS is CC BY-NC-SA 4.0 (https://zenodo.org/records/1290750). No raw dataset recordings are published. The mixed-source classifier and evaluation embeddings are local artifacts unless redistribution permissions are confirmed. To reproduce, use the committed manifest and the permitted source clips, extract embeddings (extract_embeddings.py), train (train.py), then run evaluate.py and tag.py. See the setup and dataset steps above. With already-generated models/classifiers.joblib, models/thresholds.json and data/embeddings_eval.npz, evaluation runs without raw audio or retraining. A fresh clone without those artifacts requires data acquisition and training; the under-15-minute fresh-clone target has not been verified.
