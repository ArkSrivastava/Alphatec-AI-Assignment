# Manual timeline evaluation

1. Pick five distinct 15–30 second excerpts not used for training/validation. Use your own recordings or verify the individual public-domain/CC licenses. Do not publish restricted audio.
2. In clips.csv, fill path relative to this project, source/license, and reviewed=yes **only after listening**. If none of the eight target instruments is audible, record no_target_instruments=yes.
3. In annotations.csv, record one row per actual audible interval. Use the exact class names from config.py, integer seconds and exclusive end_sec.
4. Run python compare_hand_labels.py. This produces comparisons and scores. Do not invent annotations. Report uncertainty in your manual labels.
