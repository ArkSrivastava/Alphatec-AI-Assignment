arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % cd ~/Desktop/Alphatec-AI-Assignment
arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % git add README.md q3_tone_matching/
arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % git status
On branch main
Your branch is up to date with 'origin/main'.

Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
        new file:   q3_tone_matching/.gitignore
        new file:   q3_tone_matching/README.md
        new file:   q3_tone_matching/REPORT.md
        new file:   q3_tone_matching/data/source_manifest.csv
        new file:   q3_tone_matching/download_data.py
        new file:   q3_tone_matching/equalizer.py
        new file:   q3_tone_matching/evaluate.py
        new file:   q3_tone_matching/evaluation.csv
        new file:   q3_tone_matching/features.py
        new file:   q3_tone_matching/generate_dataset.py
        new file:   q3_tone_matching/match_eq.py
        new file:   q3_tone_matching/models/eq_model.joblib
        new file:   q3_tone_matching/outputs/clean.wav
        new file:   q3_tone_matching/outputs/equalized.wav
        new file:   q3_tone_matching/outputs/restored.wav
        new file:   q3_tone_matching/outputs/restored_ml.wav
        new file:   q3_tone_matching/outputs/restored_reference.wav
        new file:   q3_tone_matching/plots/eq_example_1.png
        new file:   q3_tone_matching/plots/eq_example_2.png
        new file:   q3_tone_matching/plots/eq_example_3.png
        new file:   q3_tone_matching/plots/per_band_mae.png
        new file:   q3_tone_matching/reference_match.py
        new file:   q3_tone_matching/requirements.txt
        new file:   q3_tone_matching/restored.wav
        new file:   q3_tone_matching/train_model.py

Untracked files:
  (use "git add <file>..." to include in what will be committed)
        q3_tone_matching.zip

arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % git --no-pager diff --cached --name-only
q3_tone_matching/.gitignore
q3_tone_matching/README.md
q3_tone_matching/REPORT.md
q3_tone_matching/data/source_manifest.csv
q3_tone_matching/download_data.py
q3_tone_matching/equalizer.py
q3_tone_matching/evaluate.py
q3_tone_matching/evaluation.csv
q3_tone_matching/features.py
q3_tone_matching/generate_dataset.py
q3_tone_matching/match_eq.py
q3_tone_matching/models/eq_model.joblib
q3_tone_matching/outputs/clean.wav
q3_tone_matching/outputs/equalized.wav
q3_tone_matching/outputs/restored.wav
q3_tone_matching/outputs/restored_ml.wav
q3_tone_matching/outputs/restored_reference.wav
q3_tone_matching/plots/eq_example_1.png
q3_tone_matching/plots/eq_example_2.png
q3_tone_matching/plots/eq_example_3.png
q3_tone_matching/plots/per_band_mae.png
q3_tone_matching/reference_match.py
q3_tone_matching/requirements.txt
q3_tone_matching/restored.wav
q3_tone_matching/train_model.py
arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % git grep --cached -l 'gsk_'
arksrivastava@Arks-MacBook-Air Alphatec-AI-Assignment % 
