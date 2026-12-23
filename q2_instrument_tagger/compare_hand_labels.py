"""Compare five genuinely reviewed clips against per-second predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import BASE_DIR, HAND_DIR, INSTRUMENTS, SAMPLE_RATE
from tag import load_classifier, predict_file, draw_timeline


def binary_timeline(timeline, n):
    arr = np.zeros((n, len(INSTRUMENTS)), dtype=bool)
    for segment in timeline:
        label = segment["instrument"]
        start, end = int(segment["start_sec"]), int(segment["end_sec"])
        if label not in INSTRUMENTS or not 0 <= start < end <= n:
            raise ValueError(f"Invalid annotation: {segment}")
        arr[start:end, INSTRUMENTS.index(label)] = True
    return arr


def main():
    clips = pd.read_csv(HAND_DIR / "clips.csv", dtype=str).fillna("")
    annotations = pd.read_csv(HAND_DIR / "annotations.csv")
    if len(clips) != 5 or clips.clip_id.nunique() != 5:
        raise ValueError("Complete clips.csv with exactly 5 unique clips.")
    if clips.path.nunique() != 5 or not (clips.reviewed.str.lower() == "yes").all():
        raise ValueError("Supply 5 different clips. Actually listen and mark reviewed=yes.")
    if (clips.source_license.str.strip() == "").any():
        raise ValueError("Record source and license for each clip.")
    if not set(annotations.clip_id).issubset(set(clips.clip_id)):
        raise ValueError("Unknown annotation clip ID.")
    models, thresholds = load_classifier()
    reports = []
    lines = ["# Hand-labelled timeline comparison", "",
             "Reviewed by the author; integer-second intervals are [start, end).",
             "All eight instruments were manually considered for each clip.", ""]
    for clip in clips.itertuples(index=False):
        result, audio = predict_file(BASE_DIR / clip.path, models, thresholds)
        n = int(np.floor(len(audio) / SAMPLE_RATE + .5))
        actual = annotations[annotations.clip_id == clip.clip_id]
        truth = actual[["instrument", "start_sec", "end_sec"]].to_dict("records")
        for item in truth:
            if item["start_sec"] % 1 or item["end_sec"] % 1:
                raise ValueError("Use integer-second annotations.")
        if not truth and clip.no_target_instruments.lower() != "yes":
            raise ValueError(f"No annotations for {clip.clip_id}; explicitly confirm absence.")
        if truth and clip.no_target_instruments.lower() == "yes":
            raise ValueError(f"Conflicting absence declaration for {clip.clip_id}.")
        y = binary_timeline(truth, n)
        pred = binary_timeline(result["timeline"], n)
        intersection = (y & pred).sum()
        union = (y | pred).sum()
        f1 = f1_score(y.ravel(), pred.ravel(), zero_division=0)
        iou = intersection / union if union else 1.0
        accuracy = (y == pred).mean()
        reports.append(dict(clip_id=clip.clip_id, per_second_accuracy=accuracy,
                            micro_f1=f1, active_iou=iou))
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        draw_timeline(axes[0], audio, truth, "Manual ground truth")
        draw_timeline(axes[1], audio, result["timeline"], "Predicted timeline")
        fig.tight_layout()
        name = f"{clip.clip_id}_comparison.png"
        fig.savefig(HAND_DIR / name, dpi=130)
        plt.close(fig)
        lines += [f"## {clip.clip_id}", f"Source/license: {clip.source_license}",
                  f"Micro-F1: {f1:.3f}; active IoU: {iou:.3f}; agreement: {accuracy:.3f}",
                  "", "| manual instrument | start | end |", "|---|---:|---:|"]
        lines.extend(f"| {r['instrument']} | {r['start_sec']} | {r['end_sec']} |" for r in truth)
        lines += ["", "| predicted instrument | start | end |", "|---|---:|---:|"]
        lines.extend(f"| {r['instrument']} | {r['start_sec']} | {r['end_sec']} |"
                     for r in result["timeline"])
        lines += ["", f"![Timeline comparison]({name})", ""]
    pd.DataFrame(reports).to_csv(HAND_DIR / "timeline_scores.csv", index=False)
    (HAND_DIR / "comparison_report.md").write_text("\n".join(lines))
    print(pd.DataFrame(reports).to_string(index=False))


if __name__ == "__main__":
    main()
