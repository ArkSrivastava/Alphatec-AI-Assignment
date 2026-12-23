# Alphatec AI Technical Assignment

This repository contains my solutions to all three questions
from the Alphatec Audio Video Pvt. Ltd. AI Technical Assignment.

The projects are implemented in Python and designed to run
on a regular laptop without requiring a dedicated GPU.

## Projects

| Question | Project |
|---|---|
| Q1 | Website Assistant |
| Q2 | Instrument Activity Tagger |
| Q3 | Automatic Tone Matching |

## Q1 - Website Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers
questions about Alphatec using information collected from
its official website.

### Technologies

Python, BeautifulSoup, Sentence Transformers, FAISS,
Groq API and Streamlit.

### Results

- Website pages collected: 652
- Text chunks: 1,709
- Evaluation accuracy: 85% (17/20)
- Unsupported and adversarial question handling: 100% (5/5)

### Project Links

- [README](q1_website_assistant/README.md)
- [Technical Report](q1_website_assistant/REPORT.md)
- [Evaluation Results](q1_website_assistant/evaluation.csv)

## Q2 - Instrument Activity Tagger

A multi-label audio classification system using frozen
YAMNet embeddings and Logistic Regression to detect eight
musical instruments and estimate their activity intervals.

### Technologies

Python, TensorFlow, YAMNet, NumPy, SciPy and Scikit-learn.

### Results

- Dataset: 2,000 audio clips
- Held-out test dataset: 399 clips
- Macro F1-score: 83.60%
- Google Colab classifier training: 14.64 seconds
- 30-second CPU inference: 9.48 seconds

Timeline testing was performed using five controlled synthetic
recordings. Independent natural-music annotation remains a
limitation. Trained classifier delivery is subject to applicable
dataset permissions.

### Project Links

- [README](q2_instrument_tagger/README.md)
- [Technical Report](q2_instrument_tagger/REPORT.md)
- [Evaluation Results](q2_instrument_tagger/evaluation.csv)

## Q3 - Automatic Tone Matching

An audio processing tool that estimates ten-band equalizer
settings and attempts to restore the original audio tone.

### Technologies

Python, NumPy, SciPy, Digital Signal Processing and
Scikit-learn.

### Results

- Training examples: 3,000
- Held-out test examples: 500
- Zero baseline MAE: 6.1085 dB
- Machine learning MAE: 4.3268 dB
- Reference matching MAE: 0.0029 dB

### Project Links

- [README](q3_tone_matching/README.md)
- [Technical Report](q3_tone_matching/REPORT.md)
- [Evaluation Results](q3_tone_matching/evaluation.csv)

## Author

**Ark Srivastava**

B.Tech Computer Science and Engineering (AI & ML)

Galgotias University
