# Q3 — Automatic Tone Matching
**Ark Srivastava | Alphatec AI Technical Assignment**

## Approach
Sixty 30-second music recordings yielded 3,000 training and 500 held-out
3-second EQ examples. Ten gains (31.25 Hz–16 kHz) were sampled between
−12 and +12 dB. Artists and tracks were separated between splits.
Reference matching fits the log-power spectrum ratio with weighted least
squares. No-reference matching predicts ten gains from 64 Welch log-frequency
bins, then applies the inverse curve. Welch's 1.35 Hz frequency spacing
(32,768 samples at 44.1 kHz) preserves low-frequency detail.

## Alternatives and selection
Five-fold artist-grouped validation compared raw, mean-centered and
centered-plus-difference features and tuned Ridge alpha.
Best raw Ridge MAE was 4.2214 dB; centered Ridge (alpha 500), 4.2706 dB;
centered plus differences, 4.3190 dB. Random Forest (4.9600 dB) and MLP
(4.9609 dB) were less accurate on centered features. Centered Ridge was
selected to remove recording-volume shifts (42.1 dB training-track spread),
despite the small validation trade-off. A +20 dB waveform test changed
predictions by less than 0.001 dB for one demo clip.

## Results
| Held-out method | MAE (dB) |
|---|---:|
| Zero baseline | 6.1085 |
| Centered Ridge | 4.3236 |
| Reference | 0.0029 |

The worst bands were 62.5 Hz (5.0029), 125 Hz (4.8907) and 16 kHz (4.5752).
On 50 predicted corrections, five parametric filters achieved 0.9019 dB
curve MAE and 1.4497 dB RMSE. A separate 50-trial cascaded-biquad stress test
gave 4.3438 dB ML and 1.2267 dB reference MAE against nominal controls.
No-reference MAE decreased by 29.22% versus the baseline. Model comparison
and training took 14.80 s on the MacBook Air M1 (23 December 2026).
Flat and inverse EQ checks passed (waveform RMSE 1.536e-16 and 4.097e-16);
all four demonstration modes ran successfully. Colab verification was
attempted but blocked by a runtime endpoint error; no Colab time is claimed.

## Failures and next steps
Reference accuracy is near-perfect only for the same synthetic EQ family.
Unknown global loudness cannot be separated from uniform EQ; the optional
median-offset correction estimates relative tone. MP3 spectral floors affect
6.8% / 9.2% of the two highest test bins. Test genre coverage is uneven
(40% classical; no hip-hop/folk). I would add diverse audio, real EQ designs
and further improve low-frequency and treble estimation.
