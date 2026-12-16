# Q3 — Automatic Tone Matching
**Ark Srivastava | Alphatec AI Technical Assignment**

## Approach
The tool estimates ten graphic-EQ gains and applies inverse EQ on a CPU. I selected 60 licensed 30-second recordings from Freetzan (30 minutes), converted them to 44.1 kHz mono and split them into 3-second clips. Each band gain (31.25 Hz–16 kHz) was sampled independently between −12 and +12 dB. Six training variations per clip produced 3,000 examples; five test variations produced 500.

Reference matching uses Welch average spectra, their log-power ratio and weighted least squares. No-reference matching uses 64 log-frequency log-power features and multi-output regression. Both modes negate the estimated gains and apply the same frequency-domain EQ.

## Alternatives and model selection
Artist-grouped validation (2,400 training and 600 validation examples) compared Ridge Regression (4.4167 dB MAE), Random Forest (4.9695 dB) and a small MLP (5.0965 dB). Ridge had the lowest error and was refit on all 3,000 training examples. The MLP reached its 300-iteration cap; additional complexity did not improve validation performance.

## Results
The final 500 test examples came from ten tracks and artists not used in training.

| Held-out method | MAE (dB) |
|---|---:|
| Zero-gain baseline | 6.1085 |
| No-reference Ridge | 4.3268 |
| Reference matching | 0.0029 |

Ridge reduced MAE by 29.17% versus zero prediction and improved all ten bands. Model comparison and refit took 3.79 seconds on a MacBook Air M1; free Colab was not timed. Per-band errors and three fixed test-curve plots accompany the submission.

## Known failures and next steps
The hardest bands were 62.5 Hz (5.2929 dB), 125 Hz (5.1738 dB) and 16 kHz (4.5314 dB). Variable natural bass and limited high-frequency content are plausible explanations. Without a reference, predictions can confuse original tone with EQ and sometimes reverse gain direction. Near-perfect reference results are specific to the synthetic EQ and corresponding clips, not a guarantee on hardware. Time-varying EQ is unsupported.

I would expand source diversity, compare spectral features and test different EQ designs. The optional five-parametric-filter approximation was not implemented.
