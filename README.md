# Alphatec AI Technical Assignment

**Ark Srivastava | B.Tech CSE (AI & ML), Galgotias University**

Solutions to all three questions, implemented in Python for CPU execution on a regular laptop. The projects are independent and use separate virtual environments.

| Question | Project | Primary approach |
|---|---|---|
| Q1 | Website Assistant | RAG, hybrid retrieval and an LLM tool-calling agent |
| Q2 | Instrument Activity Tagger | Transfer learning with frozen YAMNet embeddings and masked multi-label classifiers |
| Q3 | Automatic Tone Matching | Digital signal processing and Ridge Regression |

## Q1 — Website Assistant

Answers questions from Alphatec's public website with citations, handles follow-up questions, and supports fictional local enquiry registration after user confirmation. Includes a command-line interface and Streamlit UI.

- 652 crawled pages, 144 retained after cleaning, 1,070 chunks, 384-dimensional MiniLM embeddings.
- Hybrid FAISS cosine and TF-IDF retrieval with reciprocal rank fusion; Groq GPT-OSS-20B for grounded answers and model-selected enquiry tools.
- Updated manually graded evaluation: **20/20 (100%)**, versus 17/20 (85%) originally.
- Hit@3/5: 15/15; MRR@5: 0.967. Nine regression tests passed.
- Five-turn conversation, six supplemental adversarial examples and local enquiry consent test passed on the reviewed examples.

These metrics describe a small evaluation set, not a guarantee of factual accuracy or security on all queries.

**Links:** [Setup and usage](q1_website_assistant/README.md) · [Technical report](q1_website_assistant/REPORT.md) · [Evaluation](q1_website_assistant/evaluation.csv)

## Q2 — Instrument Activity Tagger

Detects singing voice, drums, bass, acoustic guitar, electric guitar, piano, violin and saxophone, with estimated time intervals. Reuses YAMNet audio embeddings and compares Logistic Regression with a small multilayer perceptron. Unknown labels are masked rather than treated as negatives.

| Metric | Result |
|---|---:|
| Selected source clips | 2,000 |
| Train / validation / held-out | 1,302 / 299 / 399 |
| Selected classifier | Logistic Regression |
| Validation macro-F1 | 0.8893 |
| Held-out macro-precision | 0.786 |
| Held-out macro-recall | 0.909 |
| Held-out macro-F1 | 0.836 |
| Five controlled, reviewed clips — timeline micro-F1 (mean per clip) | 0.607 |
| Mean active interval IoU | 0.449 |
| Colab comparison/training | 14.64 s |

Clip-level weak labels and synthesized listening examples limit the strength of the timeline evaluation. The controlled examples are not a natural-music strongly labelled benchmark. Follow Q2's README to prepare licensed source data, regenerate embeddings and train the classifier if local artifacts are absent.

**Links:** [Setup and usage](q2_instrument_tagger/README.md) · [Technical report](q2_instrument_tagger/REPORT.md) · [Evaluation](q2_instrument_tagger/evaluation.csv) · [Timeline results](q2_instrument_tagger/hand_labelled/comparison_report.md)

## Q3 — Automatic Tone Matching

Estimates a ten-band EQ from audio with or without a clean reference and applies an inverse correction. Includes a five-filter parametric approximation and a separate cascaded-biquad stress test.

| Metric | Result |
|---|---:|
| Source audio | 60 recordings / 30 minutes |
| Train / held-out examples | 3,000 / 500 |
| Selected model | Mean-centered Ridge Regression (alpha 500) |
| Zero-gain baseline MAE | 6.1085 dB |
| No-reference MAE | 4.3236 dB |
| Reference MAE | 0.0029 dB |
| ML improvement over baseline | 29.22% |
| Five-filter curve-fit MAE / RMSE | 0.9019 / 1.4497 dB |
| Biquad stress-test ML / reference MAE | 4.3438 / 1.2267 dB |
| Model comparison and training (MacBook Air M1) | 14.80 s |

Reference results are near-exact only for the matched synthetic EQ family. The no-reference model cannot guarantee restoration of the original sound. Q3 Colab verification was attempted but blocked by a runtime endpoint error; local training, evaluation and demonstration were completed.

**Links:** [Setup and usage](q3_tone_matching/README.md) · [Technical report](q3_tone_matching/REPORT.md) · [Evaluation](q3_tone_matching/evaluation.csv) · [Plots](q3_tone_matching/plots/)

## Running the projects

Use Python 3.12, create and activate a separate virtual environment in each project folder, and install its own `requirements.txt`. See each project README for dataset preparation, training and evaluation commands.

- Q1 requires an individual Groq API key configured in a private local `.env`; never commit credentials or enquiry records. Run `python -X faulthandler chatbot.py` or `python -X faulthandler -m streamlit run app.py`.
- Q2 uses pretrained YAMNet and local CPU classifiers. It requires initial model/dataset downloads and local trained artifacts for inference.
- Q3 uses local numerical/audio-processing libraries, no API key. Run `python match_eq.py outputs/equalized.wav --reference outputs/clean.wav` after setup.

Each project contains its own technical report, evaluation outputs and reproducibility instructions.
