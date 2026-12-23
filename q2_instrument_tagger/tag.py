"""CLI: python tag.py clip.wav --plot outputs/timeline.png"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

from config import INSTRUMENTS, MODEL_DIR, OUTPUT_DIR, SAMPLE_RATE
from extract_embeddings import load_audio, extract_seconds
from scoring import probability, top3, smooth_activity, intervals

COLORS = ["#e05b61", "#e3a62d", "#2b9b79", "#3c8dbc",
          "#7856bf", "#db7c3b", "#4d9fbd", "#c65ea1"]


def load_classifier():
    artifact = joblib.load(MODEL_DIR / "classifiers.joblib")
    thresholds = json.loads((MODEL_DIR / "thresholds.json").read_text())
    if artifact["label_names"] != INSTRUMENTS:
        raise ValueError("Instrument order mismatch.")
    return artifact["models"], thresholds


def prediction_from_features(features, models, thresholds, file_name, duration):
    detections, timeline = [], []
    for name in INSTRUMENTS:
        scores = probability(models[name], features)
        confidence = top3(scores)
        threshold = thresholds[name]
        if confidence < threshold:
            continue
        active = scores >= threshold
        smoothed = smooth_activity(active)
        # Preserve genuinely detected short activity when smoothing removes all of it.
        if not smoothed.any():
            smoothed = active
        detections.append({"name": name, "confidence": round(confidence, 4)})
        for start, end in intervals(smoothed):
            timeline.append({"instrument": name, "start_sec": int(start), "end_sec": int(end)})
    detections.sort(key=lambda x: x["confidence"], reverse=True)
    timeline.sort(key=lambda x: (x["start_sec"], x["instrument"]))
    return {"file": file_name, "duration_sec": round(float(duration), 3),
            "instruments": detections, "timeline": timeline}


def predict_file(path, models=None, thresholds=None):
    path = Path(path)
    if path.suffix.lower() not in {".wav", ".mp3"}:
        raise ValueError("Input must be WAV or MP3.")
    audio = load_audio(path)
    duration = len(audio) / SAMPLE_RATE
    if not 5 <= duration <= 60:
        raise ValueError(f"Audio must be 5–60 seconds; got {duration:.2f}s.")
    if models is None or thresholds is None:
        models, thresholds = load_classifier()
    features = extract_seconds(audio)
    result = prediction_from_features(features, models, thresholds, path.name, duration)
    return result, audio


def draw_timeline(ax, audio, timeline, title):
    """Overlay coloured activity lanes directly over the audio spectrogram."""
    from scipy.signal import spectrogram
    freqs, times, power = spectrogram(audio, fs=SAMPLE_RATE, nperseg=1024, noverlap=512)
    db = 10 * np.log10(power + 1e-10)
    vmax = float(np.max(db))
    ax.pcolormesh(times, freqs, db, shading="auto", cmap="magma",
                  vmin=vmax - 65, vmax=vmax)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_xlim(0, len(audio) / SAMPLE_RATE)
    ax.set_yscale("log")
    ax.set_ylim(freqs[1], SAMPLE_RATE / 2)
    ax.set_xticks(np.arange(0, len(audio) / SAMPLE_RATE + .01, 5))
    ax.set_title(title)
    lanes = ax.twinx()
    lanes.set_ylim(-.6, len(INSTRUMENTS) - .4)
    lanes.set_yticks(range(len(INSTRUMENTS)), INSTRUMENTS)
    lanes.tick_params(axis="y", labelsize=8)
    for segment in timeline:
        j = INSTRUMENTS.index(segment["instrument"])
        lanes.barh(j, segment["end_sec"] - segment["start_sec"],
                   left=segment["start_sec"], height=.62,
                   color=COLORS[j], alpha=.72, edgecolor="white", linewidth=.6)
    return lanes


def save_plot(audio, result, path, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    draw_timeline(ax, audio, result["timeline"], "Predicted instrument activity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("--plot", "--output-plot", dest="plot", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        result, audio = predict_file(args.clip)
        path = args.plot or OUTPUT_DIR / (args.clip.stem + "_timeline.png")
        save_plot(audio, result, path, args.show)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(output + "\n")
        print(output)
        print(f"Plot: {path}", file=sys.stderr)
        print(f"Full pipeline: {time.perf_counter() - start:.2f}s", file=sys.stderr)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
