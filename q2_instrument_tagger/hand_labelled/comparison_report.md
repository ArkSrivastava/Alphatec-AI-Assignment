# Controlled timeline comparison

Five controlled MIDI-rendered listening examples using TimGM6mb; clips.csv records each as reviewed. These are controlled examples, not independent strongly labelled natural-music recordings. No singing voice appears in these examples. The reviewed annotation rows equal the planned MIDI intervals; no boundary changes are recorded.

Metrics were read from the previously measured timeline_scores.csv, not recomputed or estimated.

| Clip | Micro-F1 | Active IoU | Per-second agreement |
|---|---:|---:|---:|
| [control1](control1_comparison.png) | 0.746 | 0.595 | 0.858 |
| [control2](control2_comparison.png) | 0.634 | 0.464 | 0.812 |
| [control3](control3_comparison.png) | 0.333 | 0.200 | 0.700 |
| [control4](control4_comparison.png) | 0.697 | 0.535 | 0.875 |
| [control5](control5_comparison.png) | 0.623 | 0.453 | 0.783 |
| **Mean** | **0.607** | **0.449** | **0.806** |

## Reference intervals

| Clip | Instrument | Start (s) | End (s) |
|---|---|---:|---:|
| control1 | piano | 0 | 15 |
| control1 | drums | 5 | 15 |
| control2 | acoustic_guitar | 0 | 20 |
| control2 | bass | 5 | 15 |
| control3 | electric_guitar | 0 | 10 |
| control3 | drums | 5 | 15 |
| control4 | violin | 0 | 15 |
| control4 | piano | 5 | 20 |
| control5 | drums | 0 | 30 |
| control5 | saxophone | 5 | 25 |
| control5 | bass | 10 | 25 |

## Timeline plots

### control1

Source: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only

![Reference and predicted timeline](control1_comparison.png)

### control2

Source: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only

![Reference and predicted timeline](control2_comparison.png)

### control3

Source: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only

![Reference and predicted timeline](control3_comparison.png)

### control4

Source: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only

![Reference and predicted timeline](control4_comparison.png)

### control5

Source: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only

![Reference and predicted timeline](control5_comparison.png)
