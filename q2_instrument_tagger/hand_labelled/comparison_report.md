# Hand-labelled timeline comparison

Reviewed by the author; integer-second intervals are [start, end).
All eight instruments were manually considered for each clip.

## control1
Source/license: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only
Micro-F1: 0.746; active IoU: 0.595; agreement: 0.858

| manual instrument | start | end |
|---|---:|---:|
| piano | 0 | 15 |
| drums | 5 | 15 |

| predicted instrument | start | end |
|---|---:|---:|
| acoustic_guitar | 0 | 5 |
| drums | 0 | 15 |
| piano | 0 | 15 |
| saxophone | 0 | 2 |
| violin | 0 | 2 |
| saxophone | 3 | 4 |
| acoustic_guitar | 8 | 10 |

![Timeline comparison](control1_comparison.png)

## control2
Source/license: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only
Micro-F1: 0.634; active IoU: 0.464; agreement: 0.812

| manual instrument | start | end |
|---|---:|---:|
| acoustic_guitar | 0 | 20 |
| bass | 5 | 15 |

| predicted instrument | start | end |
|---|---:|---:|
| acoustic_guitar | 0 | 10 |
| piano | 0 | 1 |
| drums | 2 | 4 |
| piano | 3 | 17 |
| bass | 5 | 7 |
| electric_guitar | 7 | 8 |
| bass | 9 | 15 |
| electric_guitar | 9 | 15 |
| acoustic_guitar | 12 | 20 |
| drums | 18 | 20 |

![Timeline comparison](control2_comparison.png)

## control3
Source/license: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only
Micro-F1: 0.333; active IoU: 0.200; agreement: 0.700

| manual instrument | start | end |
|---|---:|---:|
| electric_guitar | 0 | 10 |
| drums | 5 | 15 |

| predicted instrument | start | end |
|---|---:|---:|
| acoustic_guitar | 0 | 10 |
| piano | 0 | 4 |
| drums | 6 | 15 |
| piano | 6 | 10 |
| singing_voice | 8 | 10 |
| bass | 10 | 15 |

![Timeline comparison](control3_comparison.png)

## control4
Source/license: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only
Micro-F1: 0.697; active IoU: 0.535; agreement: 0.875

| manual instrument | start | end |
|---|---:|---:|
| violin | 0 | 15 |
| piano | 5 | 20 |

| predicted instrument | start | end |
|---|---:|---:|
| piano | 0 | 1 |
| violin | 0 | 4 |
| piano | 5 | 20 |
| violin | 6 | 10 |
| drums | 15 | 20 |
| acoustic_guitar | 17 | 20 |
| saxophone | 17 | 19 |
| violin | 17 | 19 |

![Timeline comparison](control4_comparison.png)

## control5
Source/license: Original MIDI-note arrangement; TimGM6mb soundfont GPL-2; local evaluation only
Micro-F1: 0.623; active IoU: 0.453; agreement: 0.783

| manual instrument | start | end |
|---|---:|---:|
| drums | 0 | 30 |
| saxophone | 5 | 25 |
| bass | 10 | 25 |

| predicted instrument | start | end |
|---|---:|---:|
| bass | 0 | 5 |
| drums | 0 | 30 |
| electric_guitar | 10 | 11 |
| piano | 10 | 25 |
| violin | 10 | 11 |
| bass | 12 | 30 |
| electric_guitar | 16 | 17 |
| electric_guitar | 18 | 19 |
| violin | 18 | 19 |

![Timeline comparison](control5_comparison.png)
