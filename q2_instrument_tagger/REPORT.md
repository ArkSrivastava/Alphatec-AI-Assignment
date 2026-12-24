# Q2 - Instrument Activity Tagger
**Author:** Ark Srivastava

## Approach

A frozen pretrained YAMNet model extracts 1024-dimensional
embeddings from one-second segments of 16 kHz mono audio.
Eight independent binary classifiers detect instruments in
polyphonic recordings. Logistic Regression and MLP were
compared using validation macro F1-score. Instrument-specific
thresholds were selected by maximizing validation F1.
Per-second predictions are smoothed and merged into activity
intervals.

## Alternatives Considered

Training a CNN from scratch and fine-tuning a large pretrained
model were rejected due to computational requirements.
Frozen YAMNet with Logistic Regression was selected for its
simplicity, lightweight architecture and validation performance.

## Results

2,000 OpenMIC and IRMAS clips were divided into 1,302 training,
299 validation and 399 held-out test examples. Unknown labels
were masked, and recording groups were separated across splits.

| Instrument | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|
| Singing Voice | .957 | 1.000 | .978 | .50 |
| Drums | .824 | .977 | .894 | .28 |
| Bass | .585 | .960 | .727 | .42 |
| Acoustic Guitar | .769 | .769 | .769 | .48 |
| Electric Guitar | .636 | .903 | .747 | .56 |
| Piano | .900 | 1.000 | .947 | .50 |
| Violin | .702 | .868 | .776 | .50 |
| Saxophone | .912 | .795 | .849 | .78 |
| **Macro Average** | **.786** | **.909** | **.836** | - |

Validation macro F1: Logistic Regression .889, MLP .883.

Classifier training took 2.71 seconds on MacBook M1 and
14.64 seconds on Google Colab using precomputed embeddings.
A 30-second WAV took 9.48 seconds for CPU inference.
All five unit tests passed.

## Known Failures

The most frequent directional confusion was drums and electric
guitar: 11 false electric guitar predictions in 48 eligible
test clips. Shared transients and broadband frequency content
are possible explanations, but the acoustic cause is unverified.

Five controlled synthetic clips achieved mean timeline micro F1
of .607 and active IoU of .449. These are controlled reference
tests, not independent hand-labelled natural music evaluation.

## Future Improvements

Use precisely time-annotated training data, improve temporal
classification and confidence calibration, and conduct independent
manual evaluation on natural polyphonic recordings.

**Additional limitations.**

Singing voice had 45 positive and only 10 known negative held-out clips; its 0.978 F1 therefore has limited negative-class support. None of the five controlled timeline examples includes singing voice. Seven of eight logistic classifiers selected the smallest tested C (0.01); a future validation-only search should consider 0.001. No held-out results were used to tune that choice.
