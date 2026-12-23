# Controlled listening examples (not manually verified yet)

Five original, sample-based MIDI-note arrangements, rendered with FluidSynth and
the locally installed TimGM6mb General MIDI soundfont. No existing song or
training/test dataset audio was used. The seven isolated examples are listening
references; compare these with the five mixtures. These are synthesized instrument
patches, not recordings of live instruments. Singing voice is not included in
these controlled examples; the original held-out evaluation includes singing.

The generator creates each part as a separate stem constrained to its planned
interval and mixes the stems. All five are WAV, mono, 22050 Hz, 15–30 seconds.
The exact planned intervals are in planned_intervals.csv; they are NOT human
annotations. Real human annotation still requires listening, checking each
instrument and the time range, and correcting where appropriate.

1. Extract the archive in q2_instrument_tagger. No existing labels are overwritten.
2. Back up the old clips.csv and annotations.csv if they have any work.
3. Copy controlled_clips.csv to clips.csv. Listen to isolated examples if needed.
4. Listen to each control WAV. Compare with the planned intervals, check that
   instruments are audibly present, adjust the intervals as necessary, and
   copy only verified/edited rows to annotations.csv. Mark reviewed=yes in
   clips.csv only after actually listening and checking each recording.
5. Run python compare_hand_labels.py and review the results.
6. Run the 30-second runtime test using control5.wav with tag.py.

Report as a controlled synthetic timeline sanity check, not naturally occurring
polyphonic music or independent performance on live instruments. This is weaker
than five natural recordings labelled by ear. If the interviewer requires
natural recordings, obtain five legally usable clips and human listening labels
instead. Do not report synthetic scores as natural music accuracy.

Source: TimGM6mb, Tim Brechbill and David Bolton, GPL-2 soundfont. Local rendering
is from original note events. SoundFont is not included. Retain the provenance;
verify redistribution rights for the rendered recordings before publishing them.
For reproduction, use the included generator with a locally obtained GM soundfont
and libfluidsynth. Different SoundFonts may produce different waveforms.
